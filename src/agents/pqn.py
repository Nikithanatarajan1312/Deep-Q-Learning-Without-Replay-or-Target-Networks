"""PQN: Parallelized Q-Network (Gallici et al., 2025), written from the paper's description.

No replay buffer, no target network. Each iteration:
  1. Collect a rollout of `rollout_len` (T = 8) steps from N parallel envs with eps-greedy.
  2. Compute Q(lambda) targets backward over the rollout with the live network:
         G_t = r_{t+1} + gamma (1 - d_{t+1}) [ l_{t+1} G_{t+1} + (1 - l_{t+1}) max_a' Q(s_{t+1}, a') ]
         G_T = max_a' Q(s_T, a')                                  (bootstrap at the rollout end)
     Peng (PQN default):        l_{t+1} = lam                       (never cut)
     Watkins (--returns watkins): l_{t+1} = lam * 1[a_{t+1} greedy]   (cut after exploratory actions)
  3. Regress Q(s_t, a_t) onto G_t (targets are fixed for the whole rollout, as in PQN).

Batching (see project controls):
  controlled: one gradient update per 128 collected transitions, minibatch 128.
              N >= 16: each rollout (8N transitions) is shuffled and split into 8N/128 minibatches.
              N <  16: rollouts are accumulated until 128 transitions exist, then 1 update.
              The collection -> update delay (in transitions) is logged as `update_delay`.
  native:     one update per rollout on the whole rollout (batch 8N).

Ablation arm --traces (backward view, Watkins), replacing steps 2-3:
  after EVERY vector step, for each env e (own trace z_e, Sutton & Barto 2018, Ch. 12):
      delta_e = r + gamma (1 - d) max_a' Q(s', a'; w) - Q(s, a; w)
      z_e    <- gamma lam 1[a greedy] z_e + grad_w Q(s, a; w)        (z_e <- 0 after episode end)
      grad   <- -mean_e(delta_e z_e)  -> same Adam optimizer + grad clipping as PQN
  Updates are online (one per vector step), so the batching condition does not apply.
  Comparing PQN -> --returns watkins isolates "cut vs. no cut";
  comparing --returns watkins -> --traces isolates "forward vs. backward view".

eps decays linearly 1.0 -> 0.01 over the first 5% of TOTAL transitions (summed over envs).
Lambda-return horizon is always the 8-step rollout, so targets are identical across batching
conditions; only the update schedule changes.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch

from src.agents.common import epsilon_at, watkins_trace_update
from src.components.normalization import ObsNormalizer, RewardScaler
from src.components.obgd import ObGD
from src.components.sparse_init import sparse_init_
from src.envs import VecMinAtar
from src.evaluate import evaluate, make_q_fn
from src.logger import CSVLogger, TrainLogger, is_diverged, save_summary
from src.networks import QNetwork

DEFAULT_LR = 2.5e-4      # chosen by sweep {1e-4, 2.5e-4, 5e-4} on Breakout N=128, 5 seeds (IQM 21.6 vs 21.0 vs 14.7)
DEFAULT_LAMBDA = 0.65    # Gallici et al. (2025), best on Atari-10
MAX_GRAD_NORM = 10.0


@torch.no_grad()
def lambda_targets(net: torch.nn.Module, obs: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor,
                   last_obs: torch.Tensor, gamma: float, lam: float,
                   greedy: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Q(lambda) targets for a rollout: Peng if `greedy` is None, Watkins otherwise.

    obs: (T, N, C, H, W) states s_0..s_{T-1}; rewards/dones: (T, N) for the step out of s_t;
    last_obs: (N, C, H, W) = s_T; greedy: (T, N) bool, whether a_t was the greedy action.
    With auto-reset, obs[t+1] after a terminal step is the next episode's first state, but
    (1 - done) zeroes its contribution, so it is never used. Returns G: (T, N).
    """
    T, N = rewards.shape
    next_obs = torch.cat([obs[1:], last_obs.unsqueeze(0)], dim=0)          # s_1..s_T
    max_q_next = net(next_obs.flatten(0, 1)).max(dim=1).values.view(T, N)
    targets = torch.empty_like(rewards)
    g_next = max_q_next[-1]                                               # G_T = max_a Q(s_T, a)
    for t in reversed(range(T)):
        if greedy is None or t == T - 1:  # at t = T-1, G_{t+1} = max Q(s_T) anyway, so the cut is moot
            lam_t = lam
        else:
            lam_t = lam * greedy[t + 1].to(rewards.dtype)                 # Watkins: cut after a non-greedy a_{t+1}
        g = rewards[t] + gamma * (1.0 - dones[t]) * (lam_t * g_next + (1.0 - lam_t) * max_q_next[t])
        targets[t] = g
        g_next = g
    return targets


def peng_lambda_targets(net, obs, rewards, dones, last_obs, gamma, lam):
    return lambda_targets(net, obs, rewards, dones, last_obs, gamma, lam, greedy=None)


def run(args, run_dir: str) -> None:
    device = torch.device(args.device)
    N, T, total = args.num_envs, args.rollout_len, args.total_transitions
    gamma = args.gamma
    lam = DEFAULT_LAMBDA if args.lam is None else args.lam
    lr = DEFAULT_LR if args.lr is None else args.lr
    mb = args.minibatch
    watkins = args.returns == "watkins" or args.traces

    env = VecMinAtar(args.game, N, seed=args.seed)
    net = QNetwork(env.obs_shape[0], env.num_actions, layer_norm=not args.no_layer_norm).to(device)
    if args.sparse_init:
        sparse_init_(net)
    params = list(net.parameters())
    obgd = ObGD(params, lr, args.kappa) if args.obgd else None
    opt = torch.optim.Adam(params, lr=lr) if obgd is None else None
    normalizer = ObsNormalizer() if args.normalize else None
    reward_scaler = RewardScaler(gamma) if args.normalize else None

    stat_keys = ["epsilon", "loss", "q_abs_mean", "td_abs_mean", "update_delay", "batch_size"]
    if obgd is not None:
        stat_keys.append("effective_lr")
    log = TrainLogger(run_dir, stat_keys=stat_keys)
    eval_log = CSVLogger(run_dir, "eval")
    q_fn = make_q_fn(net, normalizer.normalize if normalizer is not None else None, device=args.device)
    t0 = time.time()

    def prepare_obs(raw_obs: torch.Tensor) -> torch.Tensor:
        if normalizer is None:
            return raw_obs
        raw_obs = raw_obs.to(device)
        normalizer.update(raw_obs)
        return normalizer.normalize(raw_obs).cpu()

    def step_optimizer(td_abs_mean: float) -> None:
        if obgd is not None:
            log.stat(effective_lr=obgd.step_batch(td_abs_mean))
        else:
            torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
            opt.step()

    def update(batch: Dict[str, torch.Tensor], t_now: int) -> bool:
        """One gradient step on a batch of (obs, act, target). Returns False if the network diverged."""
        q = net(batch["obs"].to(device)).gather(1, batch["act"].to(device).unsqueeze(1)).squeeze(1)
        td = batch["target"].to(device) - q
        loss = 0.5 * td.pow(2).mean()
        net.zero_grad(set_to_none=True)
        loss.backward()
        td_abs_mean = td.detach().abs().mean().item()
        step_optimizer(td_abs_mean)
        log.stat(loss=loss.item(), q_abs_mean=q.abs().mean().item(), td_abs_mean=td_abs_mean,
                 update_delay=(t_now - batch["collected_at"]).float().mean().item(),
                 batch_size=float(len(td)))
        return not (log.diverged or is_diverged(net, loss.item()))

    # backward-view state: one trace per env
    traces = [[torch.zeros_like(p) for p in params] for _ in range(N)] if args.traces else None

    def trace_update(obs, actions, is_greedy, rew, done, next_obs) -> bool:
        """Online Watkins Q(lambda) step for all envs (backward view). Returns False if diverged."""
        with torch.no_grad():
            max_q_next = net(next_obs.to(device)).max(dim=1).values.cpu()
        deltas, q_vals = [], []
        for e in range(N):
            q_e = net(obs[e:e + 1].to(device))[0, actions[e]]
            grads = torch.autograd.grad(q_e, params)
            traces[e] = watkins_trace_update(traces[e], grads, gamma, lam, bool(is_greedy[e]))
            deltas.append(float(rew[e] + gamma * (1.0 - done[e]) * max_q_next[e] - q_e.item()))
            q_vals.append(abs(q_e.item()))
        for i, p in enumerate(params):  # gradient of the pseudo-loss -mean_e(delta_e * z_e)
            p.grad = -sum(deltas[e] * traces[e][i] for e in range(N)) / N
        td_abs = sum(abs(d) for d in deltas) / N
        step_optimizer(td_abs)
        for e in range(N):
            if done[e]:
                traces[e] = [torch.zeros_like(p) for p in params]
        log.stat(loss=0.5 * sum(d * d for d in deltas) / N, q_abs_mean=sum(q_vals) / N,
                 td_abs_mean=td_abs, update_delay=0.0, batch_size=float(N))
        return not (log.diverged or is_diverged(None, td_abs))

    pool: List[Dict[str, torch.Tensor]] = []   # controlled batching: transitions awaiting an update
    pool_size = 0
    num_updates = 0
    diverged = False
    next_eval = args.eval_every
    last_eval_t = -1
    t = 0
    obs = prepare_obs(env.reset())

    while t < total and not diverged:
        # ---- 1. collect one rollout (--traces: also update after every step) ----
        obs_buf = torch.empty((T, N) + env.obs_shape)
        act_buf = torch.empty((T, N), dtype=torch.long)
        rew_buf = torch.empty((T, N))
        done_buf = torch.empty((T, N))
        greedy_buf = torch.empty((T, N), dtype=torch.bool)
        when_buf = torch.empty((T, N), dtype=torch.long)
        for k in range(T):
            eps = epsilon_at(t, total)
            with torch.no_grad():
                greedy = net(obs.to(device)).argmax(dim=1).cpu()
            explore = torch.rand(N) < eps
            actions = torch.where(explore, torch.randint(env.num_actions, (N,)), greedy)
            next_obs, rew, done, finished = env.step(actions.numpy())
            next_obs = prepare_obs(next_obs)
            if reward_scaler is not None:
                rew = reward_scaler.scale(rew, done)
            obs_buf[k], act_buf[k], rew_buf[k], done_buf[k] = obs, actions, rew, done
            greedy_buf[k] = actions == greedy
            t += N
            when_buf[k] = t
            for ret, length in finished:
                log.episode(ret, length)
            if args.traces and not diverged:
                diverged = not trace_update(obs, actions, greedy_buf[k], rew, done, next_obs)
                num_updates += 1
            obs = next_obs
        log.stat(epsilon=eps)

        if not args.traces:
            # ---- 2. Q(lambda) targets (fixed for this rollout) ----
            targets = lambda_targets(net, obs_buf.to(device), rew_buf.to(device), done_buf.to(device),
                                     obs.to(device), gamma, lam,
                                     greedy=greedy_buf.to(device) if watkins else None).cpu()
            rollout = {"obs": obs_buf.flatten(0, 1), "act": act_buf.flatten(), "target": targets.flatten(),
                       "collected_at": when_buf.flatten()}

            # ---- 3. updates ----
            if args.batching == "native":
                ok = update(rollout, t)
                num_updates += 1
                diverged = not ok
            else:
                perm = torch.randperm(T * N)
                pool.append({k: v[perm] for k, v in rollout.items()})
                pool_size += T * N
                while pool_size >= mb and not diverged:
                    flat = {k: torch.cat([p[k] for p in pool]) for k in pool[0]}
                    batch = {k: v[:mb] for k, v in flat.items()}
                    rest = {k: v[mb:] for k, v in flat.items()}
                    pool, pool_size = ([rest] if len(rest["act"]) else []), len(rest["act"])
                    diverged = not update(batch, t)
                    num_updates += 1
        elif not diverged and is_diverged(net):  # full parameter check once per rollout
            diverged = True

        if diverged:
            log.diverged = True
        log.step(t)

        # ---- periodic evaluation ----
        if t >= next_eval and not diverged:
            eval_log.log({"transitions": t, **evaluate(q_fn, args.game, args.eval_episodes, seed=args.seed)})
            last_eval_t = t
            while next_eval <= t:
                next_eval += args.eval_every

    if not diverged and last_eval_t != t:  # final eval, unless one just ran at this exact step
        eval_log.log({"transitions": t, **evaluate(q_fn, args.game, args.eval_episodes, seed=args.seed)})
    log.close(t)
    eval_log.close()
    save_summary(run_dir, transitions=t, updates=num_updates, diverged=diverged,
                 wallclock_s=round(time.time() - t0, 1), lr=lr, lam=lam,
                 returns="watkins" if watkins else "peng", traces=bool(args.traces),
                 transitions_per_s=round(t / max(time.time() - t0, 1e-9), 1))

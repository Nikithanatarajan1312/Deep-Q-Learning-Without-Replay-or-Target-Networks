"""PQN: Parallelized Q-Network (Gallici et al., 2025), written from the paper's description.

No replay buffer, no target network. Each iteration:
  1. Collect a rollout of `rollout_len` (T = 8) steps from N parallel envs with eps-greedy.
  2. Compute Peng Q(lambda) targets backward over the rollout with the live network:
         G_t = r_{t+1} + gamma (1 - d_{t+1}) [ lam G_{t+1} + (1 - lam) max_a' Q(s_{t+1}, a') ]
         G_T = max_a' Q(s_T, a')                                  (bootstrap at the rollout end)
  3. Regress Q(s_t, a_t) onto G_t (targets are fixed for the whole rollout, as in PQN).

Batching (see project controls):
  controlled: one gradient update per 128 collected transitions, minibatch 128.
              N >= 16: each rollout (8N transitions) is shuffled and split into 8N/128 minibatches.
              N <  16: rollouts are accumulated until 128 transitions exist, then 1 update.
              The collection -> update delay (in transitions) is logged as `update_delay`.
  native:     one update per rollout on the whole rollout (batch 8N).

eps decays linearly 1.0 -> 0.01 over the first 5% of TOTAL transitions (summed over envs).
Lambda-return horizon is always the 8-step rollout, so targets are identical across batching
conditions; only the update schedule changes.
"""
from __future__ import annotations

import time
from typing import Dict, List

import torch
import torch.nn.functional as F

from src.components.sparse_init import sparse_init_
from src.envs import VecMinAtar
from src.evaluate import evaluate, make_q_fn
from src.logger import CSVLogger, TrainLogger, is_diverged, save_summary
from src.networks import QNetwork

DEFAULT_LR = 2.5e-4      # tentative until the LR sweep (step 11)
DEFAULT_LAMBDA = 0.65    # Gallici et al. (2025), best on Atari-10
MAX_GRAD_NORM = 10.0
EPS_START, EPS_END, EPS_FRACTION = 1.0, 0.01, 0.05


def epsilon_at(t: int, total: int) -> float:
    frac = min(1.0, t / (EPS_FRACTION * total))
    return EPS_START + frac * (EPS_END - EPS_START)


@torch.no_grad()
def peng_lambda_targets(net: torch.nn.Module, obs: torch.Tensor, rewards: torch.Tensor,
                        dones: torch.Tensor, last_obs: torch.Tensor, gamma: float, lam: float) -> torch.Tensor:
    """Peng Q(lambda) targets for a rollout.

    obs: (T, N, C, H, W) states s_0..s_{T-1}; rewards/dones: (T, N) for the step out of s_t;
    last_obs: (N, C, H, W) = s_T. With auto-reset, obs[t+1] after a terminal step is the next
    episode's first state, but (1 - done) zeroes its contribution, so it is never used.
    Returns G: (T, N).
    """
    T, N = rewards.shape
    next_obs = torch.cat([obs[1:], last_obs.unsqueeze(0)], dim=0)          # s_1..s_T
    max_q_next = net(next_obs.flatten(0, 1)).max(dim=1).values.view(T, N)
    targets = torch.empty_like(rewards)
    g_next = max_q_next[-1]                                               # G_T = max_a Q(s_T, a)
    for t in reversed(range(T)):
        not_done = 1.0 - dones[t]
        g = rewards[t] + gamma * not_done * (lam * g_next + (1.0 - lam) * max_q_next[t])
        targets[t] = g
        g_next = g
    return targets


def run(args, run_dir: str) -> None:
    if args.obgd or args.normalize or args.traces:
        raise NotImplementedError("--obgd / --normalize / --traces are wired up in step 16")

    device = torch.device(args.device)
    N, T, total = args.num_envs, args.rollout_len, args.total_transitions
    gamma = args.gamma
    lam = DEFAULT_LAMBDA if args.lam is None else args.lam
    lr = DEFAULT_LR if args.lr is None else args.lr
    mb = args.minibatch

    env = VecMinAtar(args.game, N, seed=args.seed)
    net = QNetwork(env.obs_shape[0], env.num_actions, layer_norm=not args.no_layer_norm).to(device)
    if args.sparse_init:
        sparse_init_(net)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    log = TrainLogger(run_dir, stat_keys=["epsilon", "loss", "q_abs_mean", "td_abs_mean",
                                          "update_delay", "batch_size"])
    eval_log = CSVLogger(run_dir, "eval")
    q_fn = make_q_fn(net, device=args.device)
    t0 = time.time()

    def update(batch: Dict[str, torch.Tensor], t_now: int) -> bool:
        """One gradient step on a batch. Returns False if the network diverged."""
        q = net(batch["obs"].to(device)).gather(1, batch["act"].to(device).unsqueeze(1)).squeeze(1)
        td = batch["target"].to(device) - q
        loss = 0.5 * td.pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD_NORM)
        opt.step()
        log.stat(loss=loss.item(), q_abs_mean=q.abs().mean().item(), td_abs_mean=td.abs().mean().item(),
                 update_delay=(t_now - batch["collected_at"]).float().mean().item(),
                 batch_size=float(len(td)))
        return not is_diverged(net, loss.item())

    pool: List[Dict[str, torch.Tensor]] = []   # controlled batching: transitions awaiting an update
    pool_size = 0
    num_updates = 0
    diverged = False
    next_eval = args.eval_every
    last_eval_t = -1
    t = 0
    obs = env.reset()

    while t < total and not diverged:
        # ---- 1. collect one rollout ----
        obs_buf = torch.empty((T, N) + env.obs_shape)
        act_buf = torch.empty((T, N), dtype=torch.long)
        rew_buf = torch.empty((T, N))
        done_buf = torch.empty((T, N))
        when_buf = torch.empty((T, N), dtype=torch.long)
        for k in range(T):
            eps = epsilon_at(t, total)
            with torch.no_grad():
                greedy = net(obs.to(device)).argmax(dim=1).cpu()
            explore = torch.rand(N) < eps
            actions = torch.where(explore, torch.randint(env.num_actions, (N,)), greedy)
            next_obs, rew, done, finished = env.step(actions.numpy())
            obs_buf[k], act_buf[k], rew_buf[k], done_buf[k] = obs, actions, rew, done
            t += N
            when_buf[k] = t
            for ret, length in finished:
                log.episode(ret, length)
            obs = next_obs
        log.stat(epsilon=eps)

        # ---- 2. Peng Q(lambda) targets (fixed for this rollout) ----
        targets = peng_lambda_targets(net, obs_buf.to(device), rew_buf.to(device), done_buf.to(device),
                                      obs.to(device), gamma, lam).cpu()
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
                 transitions_per_s=round(t / max(time.time() - t0, 1e-9), 1))

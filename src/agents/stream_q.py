"""Single-environment Streaming Q(lambda), adapted to the shared MinAtar network."""
from __future__ import annotations

import time

import torch

from src.agents.common import epsilon_at, watkins_trace_update
from src.components.normalization import ObsNormalizer, RewardScaler
from src.components.obgd import ObGD
from src.components.sparse_init import sparse_init_
from src.envs import VecMinAtar
from src.evaluate import evaluate, make_q_fn
from src.logger import CSVLogger, TrainLogger, is_diverged, save_summary
from src.networks import QNetwork

DEFAULT_LR = 1.0
DEFAULT_LAMBDA = 0.8
PARAM_CHECK_EVERY = 10_000


def run(args, run_dir: str) -> None:
    device = torch.device(args.device)
    total, gamma = args.total_transitions, args.gamma
    lam = DEFAULT_LAMBDA if args.lam is None else args.lam
    lr = DEFAULT_LR if args.lr is None else args.lr
    env = VecMinAtar(args.game, num_envs=1, seed=args.seed)
    net = QNetwork(env.obs_shape[0], env.num_actions, layer_norm=not args.no_layer_norm).to(device)
    sparse_init_(net)
    params = list(net.parameters())
    optimizer = ObGD(params, lr, args.kappa)
    trace = [torch.zeros_like(p) for p in params]

    normalizer = ObsNormalizer()
    reward_scaler = RewardScaler(gamma)
    q_fn = make_q_fn(net, normalizer.normalize, device=args.device)
    log = TrainLogger(run_dir, stat_keys=["epsilon", "loss", "q_abs_mean", "td_abs_mean", "effective_lr"])
    eval_log = CSVLogger(run_dir, "eval")
    t0 = time.time()
    diverged = False
    last_eval_t = 0

    obs = env.reset().to(device)
    normalizer.update(obs)
    obs = normalizer.normalize(obs)
    for t in range(1, total + 1):
        eps = epsilon_at(t - 1, total)
        q_values = net(obs)[0]
        greedy_action = int(q_values.detach().argmax())
        action = int(torch.randint(env.num_actions, ())) if torch.rand(()) < eps else greedy_action

        next_obs, reward, done, finished = env.step([action])
        for ret, length in finished:
            log.episode(ret, length)
        scaled_reward = reward_scaler.scale(reward, done).item()
        next_obs = next_obs.to(device)
        normalizer.update(next_obs)
        next_obs = normalizer.normalize(next_obs)

        q = q_values[action]
        with torch.no_grad():
            # VecMinAtar auto-resets, so the new episode has zero contribution to this target.
            bootstrap = 0.0 if done[0] else gamma * net(next_obs).max().item()
            q_value = q.item()
            delta = scaled_reward + bootstrap - q_value
        grads = torch.autograd.grad(q, params)
        trace = watkins_trace_update(trace, grads, gamma, lam, action == greedy_action)
        effective_lr = optimizer.step(trace, delta)
        if done[0]:
            for z in trace:
                z.zero_()

        log.stat(epsilon=eps, loss=0.5 * delta * delta, q_abs_mean=abs(q_value),
                 td_abs_mean=abs(delta), effective_lr=effective_lr)
        if log.diverged or (t % PARAM_CHECK_EVERY == 0 and is_diverged(net)):
            diverged = log.diverged = True
        log.step(t)
        if diverged:
            break
        if t % args.eval_every == 0 or t == total:
            if is_diverged(net):
                diverged = log.diverged = True
                break
            eval_log.log({"transitions": t, **evaluate(q_fn, args.game, args.eval_episodes, seed=args.seed)})
            last_eval_t = t
        obs = next_obs

    log.close(t)
    eval_log.close()
    elapsed = time.time() - t0
    save_summary(run_dir, transitions=t, updates=t, diverged=diverged,
                 wallclock_s=round(elapsed, 1), transitions_per_s=round(t / max(elapsed, 1e-9), 1),
                 lr=lr, lam=lam, kappa=args.kappa, last_eval_transitions=last_eval_t)

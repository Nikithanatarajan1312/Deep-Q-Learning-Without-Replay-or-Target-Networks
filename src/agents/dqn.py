"""DQN baseline (Mnih et al., 2015) with the MinAtar settings of Young & Tian (2019).

Keeps both stabilizers that PQN and Stream Q(lambda) remove:
  - replay buffer of the last 100k transitions, uniform minibatches of 32;
  - target network w-, hard-copied from the online network every 1000 updates.
  delta = r + gamma (1 - d) max_a' Q(s', a'; w-) - Q(s, a; w),   Huber loss.
One update per environment step after a 5k-transition warm-up.

Deliberate differences from Young & Tian, so all agents share the same controls:
  - same QNetwork as every other agent (with LayerNorm);
  - eps decays 1.0 -> 0.01 over the first 5% of transitions (they use 1.0 -> 0.1 over 100k).
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from src.agents.common import epsilon_at
from src.envs import VecMinAtar
from src.evaluate import evaluate, make_q_fn
from src.logger import CSVLogger, TrainLogger, is_diverged, save_summary
from src.networks import QNetwork

# Young & Tian (2019) MinAtar DQN settings
BUFFER_SIZE = 100_000
BATCH_SIZE = 32
TARGET_UPDATE_EVERY = 1_000      # in updates
REPLAY_START = 5_000             # transitions collected before learning starts
DEFAULT_LR = 2.5e-4              # RMSProp step size
RMS_ALPHA, RMS_EPS = 0.95, 0.01  # squared-grad momentum, min squared grad (centered RMSProp)
PARAM_CHECK_EVERY = 10_000       # full non-finite parameter check (loss is checked every update)


class ReplayBuffer:
    """Circular buffer. Observations are binary, so they are stored as uint8 (4x smaller)."""

    def __init__(self, capacity: int, obs_shape: tuple):
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.obs = torch.zeros((capacity,) + obs_shape, dtype=torch.uint8)
        self.next_obs = torch.zeros((capacity,) + obs_shape, dtype=torch.uint8)
        self.act = torch.zeros(capacity, dtype=torch.long)
        self.rew = torch.zeros(capacity)
        self.done = torch.zeros(capacity)

    def add(self, obs, act, rew, next_obs, done) -> None:
        i = self.pos
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i] = next_obs, done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = torch.randint(self.size, (batch_size,))
        return (self.obs[idx].float(), self.act[idx], self.rew[idx],
                self.next_obs[idx].float(), self.done[idx])


def run(args, run_dir: str) -> None:
    device = torch.device(args.device)
    total, gamma = args.total_transitions, args.gamma
    lr = DEFAULT_LR if args.lr is None else args.lr

    env = VecMinAtar(args.game, num_envs=1, seed=args.seed)
    net = QNetwork(env.obs_shape[0], env.num_actions, layer_norm=not args.no_layer_norm).to(device)
    target_net = QNetwork(env.obs_shape[0], env.num_actions, layer_norm=not args.no_layer_norm).to(device)
    target_net.load_state_dict(net.state_dict())
    target_net.requires_grad_(False)
    opt = torch.optim.RMSprop(net.parameters(), lr=lr, alpha=RMS_ALPHA, eps=RMS_EPS, centered=True)
    buffer = ReplayBuffer(BUFFER_SIZE, env.obs_shape)

    log = TrainLogger(run_dir, stat_keys=["epsilon", "loss", "q_abs_mean", "td_abs_mean"])
    eval_log = CSVLogger(run_dir, "eval")
    q_fn = make_q_fn(net, device=args.device)
    t0 = time.time()

    num_updates, diverged = 0, False
    next_eval, last_eval_t = args.eval_every, -1
    obs = env.reset()
    t = 0
    while t < total and not diverged:
        # ---- act ----
        eps = epsilon_at(t, total)
        if torch.rand(()) < eps:
            action = int(torch.randint(env.num_actions, ()))
        else:
            with torch.no_grad():
                action = int(net(obs.to(device)).argmax(dim=1).item())
        next_obs, rew, done, finished = env.step([action])
        # with auto-reset, next_obs after a terminal step is the next episode's start;
        # (1 - done) zeroes the bootstrap, so the stored value is never used
        buffer.add(obs[0], action, rew[0], next_obs[0], done[0])
        obs = next_obs
        t += 1
        for ret, length in finished:
            log.episode(ret, length)

        # ---- learn ----
        if t >= REPLAY_START:
            o, a, r, o2, d = (x.to(device) for x in buffer.sample(BATCH_SIZE))
            with torch.no_grad():
                target = r + gamma * (1.0 - d) * target_net(o2).max(dim=1).values
            q = net(o).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            num_updates += 1
            if num_updates % TARGET_UPDATE_EVERY == 0:
                target_net.load_state_dict(net.state_dict())

            loss_v = loss.item()
            if t % 100 == 0:  # stats every 100 updates keeps logging cheap
                log.stat(epsilon=eps, loss=loss_v, q_abs_mean=q.abs().mean().item(),
                         td_abs_mean=(target - q).abs().mean().item())
            if is_diverged(None, loss_v) or (num_updates % PARAM_CHECK_EVERY == 0 and is_diverged(net)):
                diverged = True
                log.diverged = True
        log.step(t)

        # ---- periodic evaluation ----
        if t >= next_eval and not diverged:
            eval_log.log({"transitions": t, **evaluate(q_fn, args.game, args.eval_episodes, seed=args.seed)})
            last_eval_t = t
            next_eval += args.eval_every

    if not diverged and last_eval_t != t:
        eval_log.log({"transitions": t, **evaluate(q_fn, args.game, args.eval_episodes, seed=args.seed)})
    log.close(t)
    eval_log.close()
    save_summary(run_dir, transitions=t, updates=num_updates, diverged=diverged,
                 wallclock_s=round(time.time() - t0, 1), lr=lr,
                 transitions_per_s=round(t / max(time.time() - t0, 1e-9), 1))

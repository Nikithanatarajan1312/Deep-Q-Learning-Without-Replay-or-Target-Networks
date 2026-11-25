"""DQN baseline (Mnih et al., 2015) with MinAtar settings (Young & Tian, 2019). Owner: Nikitha.

TODO(N):
  - replay buffer (MinAtar: 100k), uniform minibatches (32)
  - target network, hard update every 1000 updates (MinAtar setting; confirm)
  - eps-greedy 1.0 -> 0.1 (MinAtar) or 0.01 (our controls) - decide and log
  - loss on delta = r + gamma(1-d) max_a' Q(s',a'; w-) - Q(s,a; w)
  - same QNetwork as other agents; log return, |Q|, |TD| and periodic evaluate()
  - stop cleanly + log if is_diverged()
"""


def run(args, run_dir: str) -> None:
    raise NotImplementedError("TODO(Nikitha): DQN")

"""Streaming Q(lambda) (Elsayed et al., 2024). Owner: Simantini.

One env, one transition at a time, no buffer, no target net, no batches.
TODO(S):
  - QNetwork(layer_norm=True) + components.sparse_init
  - components.normalization: running obs normalizer, reward scaling by return spread
  - delta_t = r + gamma(1-d) max_a' Q(s',a'; w) - Q(s,a; w)          (live weights)
  - z_t = gamma*lam*z_{t-1} + grad_w Q(s_t, a_t; w)
  - reset z to 0 at episode end AND after a non-greedy action (Watkins)
  - components.obgd step: alpha_t = min(alpha, 1/(kappa*max(|delta|,1)*||z||_1)); w <- w + alpha_t*delta*z
  - log return, |Q|, |TD|, effective alpha_t; periodic evaluate(); divergence check
"""


def run(args, run_dir: str) -> None:
    raise NotImplementedError("TODO(Simantini): streaming Q(lambda)")

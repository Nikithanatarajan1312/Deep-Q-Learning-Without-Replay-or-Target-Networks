"""PQN (Gallici et al., 2025). Owner: Nikitha.

TODO(N):
  - VecMinAtar with args.num_envs; rollouts of args.rollout_len (8) steps
  - eps linear 1.0 -> 0.01 over first 5% of TOTAL transitions (count num_envs per vector step)
  - Peng Q(lambda) targets, computed backward with the live network:
        G_t = r_{t+1} + gamma(1-d_{t+1}) [lam G_{t+1} + (1-lam) max_a' Q(s_{t+1}, a')],
        G_T = max_a' Q(s_T, a')
  - batching:
      controlled: accumulate rollouts until 128 transitions, 1 update on minibatch 128;
                  log the collection->update delay (in transitions / vector steps)
      native:     1 update per rollout with batch 8N
  - ablation flags from args: --obgd, --sparse-init, --traces (Watkins traces instead of
    lambda-returns), --normalize; implementations live in src/components/
  - log return, |Q|, |TD|, update count; periodic evaluate(); divergence check
"""


def run(args, run_dir: str) -> None:
    raise NotImplementedError("TODO(Nikitha): PQN")

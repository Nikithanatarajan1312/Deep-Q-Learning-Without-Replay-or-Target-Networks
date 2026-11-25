"""ObGD optimizer (Elsayed et al., 2024). Owner: Simantini.

alpha_t = min(alpha_base, 1 / (kappa * max(|delta_t|, 1) * ||z_t||_1)),  w <- w + alpha_t * delta_t * z_t
TODO(S): implement for the streaming trace case, then a batched variant usable inside PQN
(decide how delta/z generalize to a minibatch and note the choice in the report).
"""

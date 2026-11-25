"""Running observation normalization + reward scaling (Elsayed et al., 2024). Owner: Simantini.

TODO(S):
  - ObsNormalizer: Welford running mean/var, update(x), normalize(x), frozen in eval
  - RewardScaler: scale r by running std of the discounted return (reset per episode)
"""

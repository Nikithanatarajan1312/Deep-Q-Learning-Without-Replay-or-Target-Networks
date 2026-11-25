"""Aggregate runs -> IQM + bootstrapped 95% CIs (Agarwal et al., 2021). Owner: Simantini.

TODO(S):
  - load results/<agent>/<game>/<tag>/seed*/train.csv
  - final return = mean episodic return over last 5% of transitions
  - IQM across seeds + stratified bootstrap CI; learning curves with shaded CIs
  - collapse flag: final < 0.5 * mean final(N=128) on same game; divergence from logs (N)
  - save figures to figures/
"""

"""Sparse initialization (Elsayed et al., 2024). Owner: Nikitha.

TODO(N): def sparse_init_(model, sparsity=0.9) - zero most incoming weights per unit,
scale the rest by fan-in, zero biases. Apply to conv + linear layers.
"""

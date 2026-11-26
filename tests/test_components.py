"""Quick checks for shared components. Run: python -m tests.test_components"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.components.sparse_init import sparse_init_
from src.envs import VecMinAtar
from src.evaluate import evaluate, make_q_fn
from src.networks import QNetwork


def test_sparse_init() -> None:
    torch.manual_seed(0)
    net = QNetwork(in_channels=4, num_actions=6, layer_norm=True)
    sparse_init_(net, sparsity=0.9)

    for m in net.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            w = m.weight.view(m.weight.shape[0], -1)
            fan_in = w.shape[1]
            expected_zeros = math.ceil(0.9 * fan_in)
            zeros_per_unit = (w == 0).sum(dim=1)
            # every unit has exactly the expected number of zeros (uniform draws are never exactly 0)
            assert torch.all(zeros_per_unit == expected_zeros), (type(m).__name__, zeros_per_unit)
            # nonzero weights are within the init bound
            assert w.abs().max() <= 1.0 / math.sqrt(fan_in) + 1e-7
            # different units get different sparsity patterns
            assert not torch.equal(w[0] == 0, w[1] == 0)
            assert torch.all(m.bias == 0)

    # LayerNorm untouched
    assert torch.all(net.ln2.weight == 1) and torch.all(net.ln2.bias == 0)

    # forward pass still works and is finite
    q = net(torch.rand(8, 4, 10, 10))
    assert q.shape == (8, 6) and torch.isfinite(q).all()

    # reproducible under the same seed
    torch.manual_seed(1); a = QNetwork(4, 6); sparse_init_(a)
    torch.manual_seed(1); b = QNetwork(4, 6); sparse_init_(b)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    print("test_sparse_init: OK")


def _net_for(game: str) -> QNetwork:
    env = VecMinAtar(game, 1, seed=0)
    return QNetwork(env.obs_shape[0], env.num_actions)


def test_evaluate() -> None:
    torch.manual_seed(0)
    net = _net_for("breakout")
    q_fn = make_q_fn(net)

    out = evaluate(q_fn, "breakout", num_episodes=5, seed=0)
    assert out["eval_episodes"] == 5 and math.isfinite(out["eval_return_mean"])

    # same seed -> identical result (eval env + eps RNG are seeded)
    assert evaluate(q_fn, "breakout", 5, seed=0) == out

    # does not touch the global torch RNG (so training stays reproducible)
    torch.manual_seed(123); before = torch.rand(1)
    torch.manual_seed(123); evaluate(q_fn, "breakout", 3, seed=0); after = torch.rand(1)
    assert torch.equal(before, after)

    # eps = 1 is a random policy: Breakout random return is ~0.5 per episode
    rnd = evaluate(q_fn, "breakout", 200, seed=0, epsilon=1.0)
    assert 0.2 < rnd["eval_return_mean"] < 1.0, rnd

    # truncation cap works
    capped = evaluate(make_q_fn(_net_for("freeway")), "freeway", 2, seed=0, max_episode_steps=50)
    assert capped["eval_truncated"] == 2 and capped["eval_length_mean"] == 50

    # learning disabled: parameters unchanged
    sq = _net_for("seaquest")
    params = [p.clone() for p in sq.parameters()]
    evaluate(make_q_fn(sq), "seaquest", 2, seed=0)
    assert all(torch.equal(a, b) for a, b in zip(params, sq.parameters()))
    print("test_evaluate: OK", {k: round(v, 3) for k, v in out.items()})


class _ConstQ(torch.nn.Module):
    """Fake network: max_a Q(s, a) = value stored in channel 0, pixel (0, 0)."""
    def forward(self, x):
        v = x[:, 0, 0, 0]
        return torch.stack([v, v - 1.0], dim=1)


def test_peng_targets() -> None:
    from src.agents.pqn import peng_lambda_targets
    T, N, g = 3, 1, 0.9
    obs = torch.zeros(T, N, 1, 2, 2)
    vals = [10.0, 20.0, 30.0]                          # max Q(s_1), max Q(s_2), max Q(s_3 = last)
    obs[1, 0, 0, 0, 0], obs[2, 0, 0, 0, 0] = vals[0], vals[1]
    last = torch.zeros(N, 1, 2, 2); last[0, 0, 0, 0] = vals[2]
    r = torch.tensor([[1.0], [2.0], [3.0]])
    d = torch.zeros(T, N)
    net = _ConstQ()

    # lambda = 0 -> one-step Q-learning targets
    G = peng_lambda_targets(net, obs, r, d, last, g, 0.0)
    assert torch.allclose(G[:, 0], torch.tensor([1 + g * 10, 2 + g * 20, 3 + g * 30]))
    # lambda = 1 -> full discounted return to the rollout end, bootstrapped from max Q(s_T)
    G = peng_lambda_targets(net, obs, r, d, last, g, 1.0)
    assert torch.allclose(G[0, 0], torch.tensor(1 + g * 2 + g**2 * 3 + g**3 * 30))
    # terminal at step 1: G_1 = r_1 exactly, and G_0 bootstraps through it
    d2 = d.clone(); d2[1, 0] = 1.0
    G = peng_lambda_targets(net, obs, r, d2, last, g, 0.5)
    assert torch.isclose(G[1, 0], torch.tensor(2.0))
    assert torch.isclose(G[0, 0], torch.tensor(1 + g * (0.5 * 2.0 + 0.5 * 10)))
    print("test_peng_targets: OK")


if __name__ == "__main__":
    test_sparse_init()
    test_evaluate()
    test_peng_targets()

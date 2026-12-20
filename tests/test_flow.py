import math

import numpy as np
import pytest
import torch

from clutter_transport.flow import (
    REF_VARIANCE,
    VelocityNet,
    gaussian_optimal_loss,
    heldout_fm_loss,
    load_net,
    reorder_by_optimal_assignment,
    save_net,
    train_flow,
)

M, S1 = 1.0, 0.5
S0 = math.sqrt(REF_VARIANCE)


def gaussian_field(x, t):
    """Closed-form optimal velocity from N(0, S0^2) to N(M, S1^2) on linear paths."""
    tt = t if t.ndim == 0 else t[:, None]
    var_t = (1 - tt) ** 2 * S0**2 + tt**2 * S1**2
    cross = tt * S1**2 - (1 - tt) * S0**2
    return M + cross / var_t * (x - tt * M)


@pytest.fixture(scope="module")
def gaussian_1d_flow():
    data = np.random.default_rng(0).normal(M, S1, size=(20_000, 1)).astype(np.float32)
    net, _ = train_flow(data, 1500, hidden=64, batch=512, seed=0)
    return net, torch.from_numpy(data)


def test_gaussian_optimal_loss_matches_monte_carlo_of_the_closed_form_field():
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    rng = np.random.default_rng(1)
    n = 200_000
    x1 = rng.multivariate_normal(np.zeros(2), cov, size=n)
    z = rng.normal(0.0, S0, size=(n, 2))
    t = rng.random(n)[:, None, None]
    c0 = REF_VARIANCE * np.eye(2)
    cross = t * cov - (1 - t) * c0
    cov_t = (1 - t) ** 2 * c0 + t**2 * cov
    xt = (1 - t[:, :, 0]) * z + t[:, :, 0] * x1
    v = np.einsum("nij,nj->ni", cross @ np.linalg.inv(cov_t), xt)
    sq = np.sum((v - (x1 - z)) ** 2, axis=1)
    err = 5 * sq.std() / math.sqrt(n)
    assert abs(sq.mean() - gaussian_optimal_loss(cov)) < err


def test_flow_matching_recovers_the_one_dimensional_gaussian_velocity(gaussian_1d_flow):
    net, _ = gaussian_1d_flow
    gen = torch.Generator().manual_seed(8)
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        s_t = math.sqrt((1 - t) ** 2 * S0**2 + t**2 * S1**2)
        x = t * M + s_t * torch.randn(4000, 1, generator=gen)
        tt = torch.tensor(t)
        with torch.no_grad():
            got = net(x, tt)
        rms = torch.sqrt(torch.mean((got - gaussian_field(x, tt)) ** 2))
        assert rms < 0.07, f"rms error {rms:.3f} at t={t}"


def test_trained_flow_reaches_the_optimal_heldout_loss(gaussian_1d_flow):
    net, _ = gaussian_1d_flow
    fresh = torch.from_numpy(
        np.random.default_rng(5).normal(M, S1, size=(50_000, 1)).astype(np.float32)
    )
    best = gaussian_optimal_loss(np.array([[S1**2]]))
    got = heldout_fm_loss(net, fresh, seed=1)
    assert 0.97 * best < got < 1.03 * best


def test_optimal_assignment_is_monotone_in_one_dimension():
    gen = torch.Generator().manual_seed(6)
    z = torch.randn(64, 1, generator=gen)
    x1 = torch.randn(64, 1, generator=gen)
    paired = reorder_by_optimal_assignment(z, x1)
    rank_z = paired[:, 0].argsort().argsort()
    rank_x = x1[:, 0].argsort().argsort()
    assert torch.equal(rank_z, rank_x)


def test_network_file_round_trip(tmp_path):
    net = VelocityNet(4, hidden=16, layers=2)
    save_net(net, tmp_path / "net.pt")
    again = load_net(tmp_path / "net.pt")
    x, t = torch.randn(5, 4), torch.rand(5)
    assert torch.equal(net(x, t), again(x, t))


def test_scalar_and_vector_time_agree():
    net = VelocityNet(4, hidden=16, layers=2)
    x = torch.randn(5, 4)
    torch.testing.assert_close(net(x, torch.tensor(0.3)), net(x, torch.full((5,), 0.3)))


def test_training_calls_the_checkpoint_hook_at_the_requested_steps():
    seen = []
    data = np.random.default_rng(7).normal(size=(256, 4)).astype(np.float32)
    net, log = train_flow(
        data,
        200,
        hidden=16,
        layers=2,
        batch=64,
        checkpoints=(50, 200),
        on_checkpoint=lambda step, n: seen.append(step),
    )
    assert seen == [50, 200]
    assert len(log) == 2 and all(math.isfinite(v) for v in log)
    assert isinstance(net, VelocityNet)

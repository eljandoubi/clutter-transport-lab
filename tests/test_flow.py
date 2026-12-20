import itertools
import math

import numpy as np
import pytest
import torch
from scipy.linalg import expm

import clutter_transport.flow as flow_module
from clutter_transport.flow import (
    REF_VARIANCE,
    VelocityNet,
    gaussian_optimal_field,
    gaussian_optimal_loss,
    heldout_fm_loss,
    integrate,
    load_net,
    log_density,
    reference_log_density,
    reorder_by_optimal_assignment,
    save_net,
    to_data,
    to_reference,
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


def test_rk4_is_fourth_order_on_the_decay_equation():
    x0 = torch.ones(1, 1, dtype=torch.float64)

    def decay(x, t):
        return -x

    err = {
        k: abs(integrate(decay, x0, 0.0, 1.0, k).item() - math.exp(-1.0))
        for k in (4, 8)
    }
    assert err[8] < 1e-5
    assert 12 < err[4] / err[8] < 20


def test_rk4_backward_in_time_grows_the_solution():
    x0 = torch.ones(1, 1, dtype=torch.float64)
    out = integrate(lambda x, t: -x, x0, 1.0, 0.0, 16)
    assert abs(out.item() - math.e) < 1e-6


def test_rk4_of_the_closed_form_field_gives_the_exact_gaussian_map():
    z = torch.linspace(-2, 2, 9, dtype=torch.float64)[:, None]
    exact = M + (S1 / S0) * z
    forward, backward = {}, {}
    for k in (4, 8, 16):
        forward[k] = (to_data(gaussian_field, z, k) - exact).abs().max()
        backward[k] = (to_reference(gaussian_field, exact, k) - z).abs().max()
    assert forward[16] < 3e-6 and backward[16] < 3e-6
    assert forward[4] > forward[8] > forward[16]
    assert backward[4] > backward[8] > backward[16]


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


def test_closed_form_field_attains_the_optimal_loss_and_maps_the_covariance():
    cov = np.array([[1.0, 0.5], [0.5, 2.0]])
    field = gaussian_optimal_field(cov)
    rng = np.random.default_rng(9)
    x = torch.from_numpy(rng.multivariate_normal(np.zeros(2), cov, size=200_000))
    loss = heldout_fm_loss(field, x.float(), seed=3)
    assert abs(loss - gaussian_optimal_loss(cov)) < 0.03
    z = torch.from_numpy(rng.normal(0.0, S0, size=(100_000, 2)).astype(np.float32))
    mapped = to_data(field, z, 16).numpy()
    np.testing.assert_allclose(np.cov(mapped.T), cov, atol=0.04)
    one = field(z[:3], torch.tensor(0.4))
    many = field(z[:3], torch.full((3,), 0.4))
    torch.testing.assert_close(one, many)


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


def test_trained_flow_maps_reference_noise_to_the_data_law(gaussian_1d_flow):
    net, _ = gaussian_1d_flow
    z = torch.randn(100_000, 1, generator=torch.Generator().manual_seed(2)) * S0
    x = to_data(net, z, 16)
    assert abs(x.mean().item() - M) < 0.01
    assert abs(x.std().item() - S1) < 0.01
    assert (to_reference(net, x, 16) - z).abs().max() < 1e-3


def test_exact_log_density_matches_the_gaussian_density_in_one_dimension():
    x = torch.linspace(-0.5, 2.5, 13, dtype=torch.float64)[:, None]
    got = log_density(gaussian_field, x, 16)
    expected = -0.5 * math.log(2 * math.pi * S1**2) - (x[:, 0] - M) ** 2 / (2 * S1**2)
    np.testing.assert_allclose(got, expected, atol=1e-5)


def test_exact_and_hutchinson_trace_on_a_linear_field():
    a = np.array([[0.3, 0.2], [-0.1, -0.5]])
    a_t = torch.tensor(a, dtype=torch.float64)

    def field(x, t):
        return x @ a_t.T

    x = torch.randn(
        20_000, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3)
    )
    z = x @ torch.tensor(expm(-a), dtype=torch.float64).T
    expected = reference_log_density(z) - np.trace(a)
    exact = log_density(field, x, 16)
    np.testing.assert_allclose(exact, expected, atol=1e-6)
    hutch = log_density(
        field, x, 16, n_probes=1, generator=torch.Generator().manual_seed(4)
    )
    diff = hutch - exact
    assert diff.abs().max() <= abs(a[0, 1] + a[1, 0]) * 1.0001
    assert abs(diff.mean().item()) < 0.005


def test_optimal_assignment_is_monotone_in_one_dimension():
    gen = torch.Generator().manual_seed(6)
    z = torch.randn(64, 1, generator=gen)
    x1 = torch.randn(64, 1, generator=gen)
    paired = reorder_by_optimal_assignment(z, x1)
    rank_z = paired[:, 0].argsort().argsort()
    rank_x = x1[:, 0].argsort().argsort()
    assert torch.equal(rank_z, rank_x)


def test_optimal_assignment_matches_the_best_of_all_pairings_in_three_dimensions():
    gen = torch.Generator().manual_seed(11)
    z = torch.randn(6, 3, generator=gen)
    x1 = torch.randn(6, 3, generator=gen)

    def cost(partner):
        return ((partner - x1) ** 2).sum().item()

    best = min(cost(z[list(p)]) for p in itertools.permutations(range(6)))
    paired = reorder_by_optimal_assignment(z, x1)
    assert cost(paired) == pytest.approx(best, rel=1e-5)
    assert cost(paired) < cost(z)
    assert sorted(map(tuple, paired.tolist())) == sorted(map(tuple, z.tolist()))


def test_unknown_coupling_is_rejected():
    data = np.zeros((8, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="coupling"):
        train_flow(data, 1, coupling="OT")


def test_only_the_ot_coupling_pairs_each_batch_by_optimal_assignment(monkeypatch):
    seen = []
    original = flow_module.reorder_by_optimal_assignment

    def spy(z, x1):
        seen.append(len(x1))
        return original(z, x1)

    monkeypatch.setattr(flow_module, "reorder_by_optimal_assignment", spy)
    data = np.random.default_rng(0).normal(size=(64, 2)).astype(np.float32)
    options = {"hidden": 8, "layers": 1, "batch": 16}
    independent, _ = train_flow(data, 5, coupling="independent", **options)
    assert seen == []
    paired, _ = train_flow(data, 5, coupling="ot", **options)
    assert seen == [16] * 5
    weights = zip(independent.parameters(), paired.parameters(), strict=True)
    assert any(not torch.equal(a, b) for a, b in weights)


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

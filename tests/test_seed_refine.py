from __future__ import annotations

import math
from itertools import product

import pytest
import sim
import torch

from probixi.indexer.lattice import B_to_cell, cell_to_B
from probixi.indexer.refine import (
    RefineResult,
    _assign_hkls,
    _axis_angle_to_rotation,
    refine_cell,
    refine_multiframe_known_B,
)
from probixi.indexer.seed import sphere_seed_candidates
from probixi.io import CellParams

DT = torch.float32


def _synthetic_q(cell, U, max_index: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    # q = hkl @ (U @ cell_to_B(cell)).T over a small integer-hkl shell (origin dropped)
    B = cell_to_B(cell, dtype=DT)
    A = U.to(DT) @ B
    rng = range(-max_index, max_index + 1)
    hkl = torch.tensor(
        [list(t) for t in product(rng, rng, rng) if any(t)],
        dtype=DT,
    )
    q = hkl @ A.transpose(-1, -2)
    return q, hkl


def _best_candidate(
    A_cand: torch.Tensor, q: torch.Tensor, q_tolerance: float
) -> torch.Tensor:
    # the candidate explaining the most observed q via round(A^-1 q) -> q within tol
    A_inv = torch.linalg.inv(A_cand)
    hkl = torch.round(torch.einsum("cij,nj->cni", A_inv, q))
    q_pred = torch.einsum("cij,cnj->cni", A_cand, hkl)
    sq = ((q_pred - q.unsqueeze(0)) ** 2).sum(dim=-1)
    counts = (sq < q_tolerance * q_tolerance).sum(dim=-1)
    return A_cand[int(torch.argmax(counts))]


def test_sphere_seed_candidates_returns_candidates(cell):
    U = sim.proper_rotation(0, max_angle_deg=10)
    q, _ = _synthetic_q(cell, U)
    B = cell_to_B(cell, dtype=DT)
    cands = sphere_seed_candidates(
        q,
        B,
        q_tolerance=0.01,
        n_directions=1500,
        n_spin=60,
        top_directions=12,
        top_k=32,
    )
    assert cands.ndim == 3 and cands.shape[1:] == (3, 3)
    assert cands.shape[0] > 0
    assert cands.dtype == q.dtype


def test_best_candidate_maps_integer_hkl_within_tolerance(cell):
    U = sim.proper_rotation(1, max_angle_deg=10)
    q, _ = _synthetic_q(cell, U)
    B = cell_to_B(cell, dtype=DT)
    q_tol = 0.01
    cands = sphere_seed_candidates(
        q,
        B,
        q_tolerance=q_tol,
        n_directions=2000,
        n_spin=80,
        top_directions=16,
        top_k=32,
    )
    A = _best_candidate(cands, q, q_tol)
    hkl = torch.round(torch.linalg.solve(A, q.T).T)
    q_pred = (A @ hkl.T).T
    resid = torch.linalg.vector_norm(q_pred - q, dim=-1)
    inliers = resid < q_tol
    # the dominant lattice should explain most of the synthetic shell
    assert int(inliers.sum()) >= int(0.6 * q.shape[0])
    assert float(resid[inliers].max()) < q_tol


def test_best_candidate_reproduces_lattice_metric(cell):
    from probixi.indexer.lattice import B_to_cell

    U = sim.proper_rotation(2, max_angle_deg=10)
    q, _ = _synthetic_q(cell, U)
    B = cell_to_B(cell, dtype=DT)
    q_tol = 0.01
    cands = sphere_seed_candidates(
        q,
        B,
        q_tolerance=q_tol,
        n_directions=2000,
        n_spin=80,
        top_directions=16,
        top_k=32,
    )
    A = _best_candidate(cands, q, q_tol).to(DT)
    rec = B_to_cell(A)
    # orientation-invariant metric: sorted edges and volume match the target cell
    assert sorted((rec.a, rec.b, rec.c)) == pytest.approx(
        sorted((cell.a, cell.b, cell.c)), rel=1e-3
    )
    assert rec.volume == pytest.approx(cell.volume, rel=1e-3)


def test_identical_inputs_give_identical_candidates(cell):
    U = sim.proper_rotation(3, max_angle_deg=10)
    q, _ = _synthetic_q(cell, U)
    B = cell_to_B(cell, dtype=DT)
    kw = dict(
        q_tolerance=0.01, n_directions=1500, n_spin=60, top_directions=12, top_k=32
    )
    a = sphere_seed_candidates(q, B, **kw)
    b = sphere_seed_candidates(q, B, **kw)
    assert torch.equal(a, b)


def test_seed_rejects_bad_q_shape(cell):
    B = cell_to_B(cell, dtype=DT)
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        sphere_seed_candidates(torch.zeros(5, 2, dtype=DT), B)


def test_seed_rejects_bad_B_shape(cell):
    with pytest.raises(ValueError, match=r"\(3, 3\)"):
        sphere_seed_candidates(torch.zeros(5, 3, dtype=DT), torch.eye(2, dtype=DT))


def test_seed_too_few_peaks_returns_empty(cell):
    B = cell_to_B(cell, dtype=DT)
    out = sphere_seed_candidates(torch.zeros(1, 3, dtype=DT), B)
    assert out.shape == (0, 3, 3)


def test_refine_from_near_truth_keeps_or_lowers_rmsd(cell):
    U = sim.proper_rotation(4, max_angle_deg=8)
    q, _ = _synthetic_q(cell, U)
    B = cell_to_B(cell, dtype=DT)
    A_true = U.to(DT) @ B
    # seed slightly off the truth so refinement has something to do
    A_seed = (sim.proper_rotation(99, max_angle_deg=0.5) @ A_true).unsqueeze(0)

    [res] = refine_multiframe_known_B(
        [A_seed], [q], q_tolerance=0.01, max_iters=120, reassign_every=20
    )
    assert isinstance(res, RefineResult)
    assert int(res.n_indexed[0]) >= 6
    assert float(res.rmsd[0]) < 0.01


def test_refine_recovers_orientation_from_perturbed_seed(cell):
    U = sim.proper_rotation(5, max_angle_deg=8)
    q, _ = _synthetic_q(cell, U)
    B = cell_to_B(cell, dtype=DT)
    A_true = U.to(DT) @ B
    A_seed = (sim.proper_rotation(123, max_angle_deg=0.4) @ A_true).unsqueeze(0)

    [res] = refine_multiframe_known_B(
        [A_seed], [q], q_tolerance=0.01, max_iters=150, reassign_every=20
    )
    # refined basis predicts the synthetic q within the tolerance for indexed peaks
    A_ref = res.A[0]
    indexed = res.indexed[0]
    assert int(indexed.sum()) >= 6
    q_pred = torch.einsum("ij,nj->ni", A_ref, res.hkl[0].to(DT))
    resid = torch.linalg.vector_norm(q_pred - q, dim=-1)
    assert float(resid[indexed].max()) < 0.01


def test_refine_empty_input_returns_empty_list():
    assert refine_multiframe_known_B([], []) == []


def test_refine_misaligned_frames_raises(cell):
    B = cell_to_B(cell, dtype=DT)
    A = (torch.eye(3, dtype=DT) @ B).unsqueeze(0)
    q, _ = _synthetic_q(cell, torch.eye(3, dtype=DT))
    with pytest.raises(ValueError, match="align"):
        refine_multiframe_known_B([A], [q, q])


def test_axis_angle_omega_zero_is_identity():
    R = _axis_angle_to_rotation(torch.zeros(3, dtype=DT))
    assert torch.allclose(R, torch.eye(3, dtype=DT), atol=1e-6)


def test_axis_angle_matches_rodrigues_for_known_axis_angle():
    angle = math.radians(37.0)
    axis = torch.tensor([1.0, 2.0, -2.0], dtype=DT)
    axis = axis / torch.linalg.vector_norm(axis)
    R = _axis_angle_to_rotation(axis * angle)
    x, y, z = axis.tolist()
    K = torch.tensor([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=DT)
    eye = torch.eye(3, dtype=DT)
    expected = eye + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)
    assert torch.allclose(R, expected, atol=1e-6)


def test_axis_angle_rotates_vector_by_known_angle():
    # 90 deg about +z carries x_hat onto y_hat
    R = _axis_angle_to_rotation(torch.tensor([0.0, 0.0, math.pi / 2], dtype=DT))
    out = R @ torch.tensor([1.0, 0.0, 0.0], dtype=DT)
    assert torch.allclose(out, torch.tensor([0.0, 1.0, 0.0], dtype=DT), atol=1e-6)


def test_axis_angle_output_is_orthonormal_with_unit_determinant():
    g = torch.Generator().manual_seed(11)
    omega = torch.randn(3, generator=g, dtype=DT)
    R = _axis_angle_to_rotation(omega)
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3, dtype=DT), atol=1e-6)
    assert float(torch.linalg.det(R)) == pytest.approx(1.0, abs=1e-6)


def test_axis_angle_batched_shape_and_orthonormal():
    g = torch.Generator().manual_seed(12)
    omega = torch.randn(4, 5, 3, generator=g, dtype=DT)
    R = _axis_angle_to_rotation(omega)
    assert R.shape == (4, 5, 3, 3)
    eye = torch.eye(3, dtype=DT).expand(4, 5, 3, 3)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-6)
    dets = torch.linalg.det(R)
    assert torch.allclose(dets, torch.ones(4, 5, dtype=DT), atol=1e-6)


def test_axis_angle_rejects_bad_last_dim():
    with pytest.raises(ValueError, match="last dim 3"):
        _axis_angle_to_rotation(torch.zeros(2, dtype=DT))


def _monoclinic(a, b, c, beta_deg):
    return CellParams(
        a,
        b,
        c,
        math.radians(90.0),
        math.radians(beta_deg),
        math.radians(90.0),
        lattice_type="monoclinic",
        unique_axis="b",
        centering="C",
    )


def _refine_from_target(target, truth, seed=0, max_index=3, noise=0.0):
    # Peaks from the true cell, start at the target cell in the true orientation
    U = sim.proper_rotation(seed)
    q, _ = _synthetic_q(truth, U, max_index=max_index)
    if noise:
        q = q + noise * torch.randn(
            q.shape, generator=torch.Generator().manual_seed(seed)
        )
    A0 = U.to(DT) @ cell_to_B(target, dtype=DT)
    tol = 0.25 * float(torch.linalg.vector_norm(A0, dim=0).min())
    hkl, indexed = _assign_hkls(A0, q, tol)
    assert int(indexed.sum()) >= 6
    return refine_cell(A0, q, hkl, indexed, target, tol), q


def test_refine_cell_recovers_a_uniformly_scaled_cell():
    # a true cell 0.5% larger than the target, as in the b2AR data
    target = _monoclinic(111.94, 172.23, 41.23, 106.20)
    truth = _monoclinic(112.50, 173.09, 41.44, 106.20)
    out, _ = _refine_from_target(target, truth)
    assert out is not None
    cell = B_to_cell(out[0])
    for got, want in ((cell.a, truth.a), (cell.b, truth.b), (cell.c, truth.c)):
        assert got == pytest.approx(want, rel=2e-4)
    assert out[3] < 1e-5


def test_refine_cell_recovers_the_free_monoclinic_angle_only():
    target = _monoclinic(111.94, 172.23, 41.23, 106.20)
    truth = _monoclinic(112.30, 173.00, 41.50, 106.50)
    out, _ = _refine_from_target(target, truth, seed=3)
    assert out is not None
    cell = B_to_cell(out[0])
    assert math.degrees(cell.beta) == pytest.approx(106.50, abs=2e-3)
    assert math.degrees(cell.alpha) == pytest.approx(90.0, abs=1e-4)
    assert math.degrees(cell.gamma) == pytest.approx(90.0, abs=1e-4)


def test_refine_cell_keeps_orthorhombic_angles_fixed_under_noise():
    target = CellParams(
        50.0, 60.0, 70.0, *(math.radians(90.0),) * 3, lattice_type="orthorhombic"
    )
    truth = CellParams(
        50.3, 60.2, 70.5, *(math.radians(90.0),) * 3, lattice_type="orthorhombic"
    )
    out, _ = _refine_from_target(target, truth, seed=5, noise=2e-4)
    assert out is not None
    cell = B_to_cell(out[0])
    assert cell.a == pytest.approx(truth.a, rel=2e-3)
    assert cell.c == pytest.approx(truth.c, rel=2e-3)
    for ang in (cell.alpha, cell.beta, cell.gamma):
        assert math.degrees(ang) == pytest.approx(90.0, abs=1e-4)


def test_refine_cell_ties_tetragonal_edges():
    target = CellParams(
        50.0,
        50.0,
        70.0,
        *(math.radians(90.0),) * 3,
        lattice_type="tetragonal",
        unique_axis="c",
    )
    truth = CellParams(
        50.4,
        50.4,
        70.6,
        *(math.radians(90.0),) * 3,
        lattice_type="tetragonal",
        unique_axis="c",
    )
    out, _ = _refine_from_target(target, truth, seed=7)
    assert out is not None
    cell = B_to_cell(out[0])
    assert cell.a == pytest.approx(cell.b, rel=1e-6)
    assert cell.a == pytest.approx(truth.a, rel=2e-4)
    assert cell.c == pytest.approx(truth.c, rel=2e-4)


def test_refine_cell_also_fixes_a_misorientation():
    target = _monoclinic(111.94, 172.23, 41.23, 106.20)
    truth = _monoclinic(112.50, 173.09, 41.44, 106.20)
    U = sim.proper_rotation(11)
    q, _ = _synthetic_q(truth, U, max_index=3)
    tilt = _axis_angle_to_rotation(torch.tensor([2e-3, -1e-3, 1.5e-3], dtype=DT))
    A0 = tilt @ U.to(DT) @ cell_to_B(target, dtype=DT)
    tol = 0.25 * float(torch.linalg.vector_norm(A0, dim=0).min())
    hkl, indexed = _assign_hkls(A0, q, tol)
    out = refine_cell(A0, q, hkl, indexed, target, tol)
    assert out is not None
    A, _, indexed_r, rmsd, improved = out
    assert improved
    assert int(indexed_r.sum()) >= int(indexed.sum())
    assert rmsd < 1e-5
    assert B_to_cell(A).a == pytest.approx(truth.a, rel=2e-4)


def test_refine_cell_returns_none_when_underdetermined():
    target = _monoclinic(111.94, 172.23, 41.23, 106.20)
    A0 = sim.proper_rotation(1).to(DT) @ cell_to_B(target, dtype=DT)
    q = torch.zeros(2, 3, dtype=DT)
    hkl = torch.zeros(2, 3, dtype=DT)
    indexed = torch.ones(2, dtype=torch.bool)
    assert refine_cell(A0, q, hkl, indexed, target, 1e-3) is None


def test_refine_cell_reference_builds_its_jacobian_in_forward_mode(monkeypatch):
    # reverse mode costs one pass per residual (4 per indexed peak); forward mode one per parameter
    from probixi.kernels import use_engine

    seen = []
    real = torch.autograd.functional.jacobian

    def spy(func, inputs, **kw):
        seen.append(kw.get("strategy"))
        return real(func, inputs, **kw)

    monkeypatch.setattr(torch.autograd.functional, "jacobian", spy)
    target = CellParams(
        50.0, 60.0, 70.0, *(math.radians(90),) * 3, lattice_type="orthorhombic"
    )
    truth = CellParams(
        50.5, 60.6, 70.7, *(math.radians(90),) * 3, lattice_type="orthorhombic"
    )
    with use_engine("reference"):
        out, _ = _refine_from_target(target, truth)
    assert out is not None and seen and set(seen) == {"forward-mode"}
    assert B_to_cell(out[0]).a == pytest.approx(50.5, rel=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kernel_refines_frames_above_128_peaks_like_the_reference():
    from probixi.indexer.refine import (
        _axis_angle_to_rotation,
        refine_multiframe_known_B,
    )
    from probixi.kernels import Engine, use_engine

    pytest.importorskip("triton")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    B = torch.diag(torch.tensor([1 / 60.0, 1 / 90.0, 1 / 150.0], device=dev))
    A_list, q_list = [], []
    for n in (300, 40):  # the large frame used to send the batch to the reference
        A_true = _axis_angle_to_rotation(torch.randn(3, device=dev)) @ B
        hkl = torch.randint(-12, 13, (n, 3), device=dev).float()
        q_list.append(hkl @ A_true.T + 2e-4 * torch.randn(n, 3, device=dev))
        A_list.append(
            torch.stack(
                [
                    _axis_angle_to_rotation(0.01 * torch.randn(3, device=dev)) @ A_true
                    for _ in range(4)
                ]
            )
        )
    with use_engine(Engine.REFERENCE):
        ref = refine_multiframe_known_B(A_list, q_list)
    with use_engine(Engine.ACCELERATED):
        out = refine_multiframe_known_B(A_list, q_list)
    for r, o in zip(ref, out):
        torch.testing.assert_close(o.A, r.A, rtol=1e-5, atol=1e-7)
        assert torch.equal(o.hkl, r.hkl) and torch.equal(o.n_indexed, r.n_indexed)


@pytest.mark.parametrize("batch_min", [1, 100])
@pytest.mark.parametrize("wavelength", [None, 1.0])
@pytest.mark.parametrize("lattice", ["hexagonal", "monoclinic", "triclinic"])
def test_cell_refinement_kernels_match_each_crystal_refined_alone(
    lattice, wavelength, batch_min, monkeypatch
):
    from probixi.indexer import refine
    from probixi.indexer.refine import refine_cells
    from probixi.kernels import Engine, use_engine

    monkeypatch.setattr(refine, "_BATCH_MIN", batch_min)

    cell = {
        "hexagonal": CellParams(62.0, 62.0, 111.0, *map(math.radians, (90, 90, 120))),
        "monoclinic": _monoclinic(111.9, 172.2, 41.2, 106.2),
        "triclinic": CellParams(
            40.1, 52.3, 61.7, *map(math.radians, (84.9, 79.3, 67.8))
        ),
    }[lattice]
    cell.lattice_type = cell.lattice_type or lattice
    g = torch.Generator().manual_seed(0)
    crystals = []
    for n in (40, 150, 500):
        A = _axis_angle_to_rotation(torch.randn(3, generator=g)) @ cell_to_B(
            cell, dtype=DT
        )
        hkl = torch.randint(-12, 13, (n, 3), generator=g).to(DT)
        q = hkl @ A.T + 3e-6 * torch.randn(n, 3, generator=g)
        tilt = _axis_angle_to_rotation(2e-3 * torch.randn(3, generator=g))
        A0 = tilt @ A @ torch.diag(1 + 4e-3 * torch.randn(3, generator=g))
        crystals.append((A0, q))
    tol = 0.25 * float(torch.linalg.vector_norm(crystals[0][0], dim=0).min())
    args = [(A0, q, *_assign_hkls(A0, q, tol)) for A0, q in crystals]
    args.append((A0, q[:1], *_assign_hkls(A0, q[:1], tol)))  # underdetermined
    batch = [list(column) for column in zip(*args)]
    wavelengths = [wavelength] * len(args)
    with use_engine(Engine.REFERENCE):
        alone = refine_cells(*batch, cell, tol, wavelength=wavelengths)
    together = refine_cells(*batch, cell, tol, wavelength=wavelengths)
    assert alone[-1] is None and together[-1] is None
    for r, o in zip(alone[:-1], together[:-1]):
        torch.testing.assert_close(o[0], r[0], rtol=1e-5, atol=1e-7)
        assert torch.equal(o[1], r[1].long()) and torch.equal(o[2], r[2])
        assert o[4] == r[4]


def test_adam_step_matches_torch_adam_bit_for_bit():
    from probixi.indexer.refine import _adam_step

    g = torch.Generator().manual_seed(0)
    grads = [torch.randn(4, 7, 3, generator=g) for _ in range(40)]
    a = torch.zeros(4, 7, 3, requires_grad=True)
    b = torch.zeros(4, 7, 3, requires_grad=True)
    opt = torch.optim.Adam([a], lr=0.01)
    m, v = torch.zeros_like(b), torch.zeros_like(b)
    for t, grad in enumerate(grads, 1):
        a.grad = grad.clone()
        opt.step()
        b.grad = grad.clone()
        _adam_step(b, m, v, t, 0.01)
    assert torch.equal(a, b)

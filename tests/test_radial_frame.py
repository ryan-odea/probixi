"""End-to-end and CUDA/Triton parity tests for FrameRadialNoise and null boxes."""

from __future__ import annotations

import pytest
import torch

from probixi.kernels import use_engine
from probixi.peakfinding.noise.radial_frame import (
    FrameRadialNoise,
    _run_fit_pass,
    _run_frame_background,
)

H, W = 48, 56
PANELS = [(0, 24, 0, 56), (24, 48, 0, 56)]


def _synthetic_frames(
    n: int, device: str, seed: int = 21
) -> tuple[torch.Tensor, FrameRadialNoise]:
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    rr = ((yy - 22.0) ** 2 + (xx - 30.0) ** 2).sqrt()
    lam = 10.0 * torch.exp(-rr / 24.0) + 3.0
    G = 6.0
    frames = []
    for _ in range(n):
        scale = 0.7 + 0.6 * float(torch.rand((), generator=g))
        x = G * torch.poisson(lam * scale, generator=g) + 0.8 * torch.randn(
            (H, W), generator=g
        )
        frames.append(x)
    data = torch.stack(frames).to(device)
    noise = FrameRadialNoise(
        (H, W), beam_center=(22.0, 30.0), panels=PANELS, device=device
    )
    return data, noise


@pytest.mark.cuda
def test_radial_triton_kernels_match_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    data, noise = _synthetic_frames(12, "cuda")
    x = data.reshape(data.shape[0], -1)
    p_len = H * W
    s = torch.ones(p_len, device="cuda", dtype=torch.float32)
    read = torch.full((p_len,), 0.64, device="cuda", dtype=torch.float32)
    cap = torch.full((p_len,), 1e6, device="cuda", dtype=torch.float32)
    bins = noise.rotational.bin_idx.flatten().long()
    n_bins = int(bins.max()) + 1
    fitmask = noise.valid_mask.flatten()
    pid = noise.panel.panel_map.long()

    for last in (False, True):
        with use_engine("reference"):
            ref = _run_fit_pass(
                x, s, read, cap, fitmask, bins, n_bins, 6.0, noise.valid_mask, pid, last
            )
        with use_engine("accelerated"):
            acc = _run_fit_pass(
                x, s, read, cap, fitmask, bins, n_bins, 6.0, noise.valid_mask, pid, last
            )
        for a, b in zip(acc, ref):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-3)

    good = torch.ones(n_bins, dtype=torch.bool, device="cuda")
    rinfo = torch.ones(n_bins, dtype=torch.float32, device="cuda")
    weight = torch.full((p_len,), 0.5, dtype=torch.float32, device="cuda")
    ref_prof = ref[0].mean(0)
    with use_engine("reference"):
        fb_ref = _run_frame_background(
            x,
            s,
            read,
            6.0,
            bins,
            n_bins,
            cap,
            good,
            rinfo,
            weight,
            ref_prof,
            noise.valid_mask,
        )
    with use_engine("accelerated"):
        fb_acc = _run_frame_background(
            x,
            s,
            read,
            6.0,
            bins,
            n_bins,
            cap,
            good,
            rinfo,
            weight,
            ref_prof,
            noise.valid_mask,
        )
    for a, b in zip(fb_acc, fb_ref):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-3)


def test_frame_radial_prepare_and_observe_round_trip():
    from probixi.batch import fit_batch

    data, noise = _synthetic_frames(20, "cpu", seed=22)

    class _Src:
        n_frames = data.shape[0]

        def decode(self, idx):
            return data[list(idx)]

    fit = fit_batch(noise, _Src(), torch.float32)
    assert fit.radial is not None
    assert fit.radial.gain == pytest.approx(6.0, rel=0.15)
    views = list(data[:4].unbind(0))
    means, variances = noise.prepare(data[:4], views)
    assert means.shape == (4, H * W) and variances.shape == (4, H * W)
    noise.observe(views[0])
    pred = noise.predict(combination="pixel")
    torch.testing.assert_close(pred["mean"], means[0].view(H, W))
    torch.testing.assert_close(pred["var"], variances[0].view(H, W))

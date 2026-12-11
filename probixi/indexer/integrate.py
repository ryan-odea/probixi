from __future__ import annotations

import math
from functools import lru_cache

import torch
from torch import Tensor

A_INV_TO_NM_INV = 10.0
MIN_ANNULUS_PIXELS = 10  # fewest pixels for an empirical background estimate
SHELL_K_MAX = 4  # largest ring a shell may add to its disk
SHELL_Z_MIN = 5.0  # significance a shell needs to widen its disk
SHELL_Z_GAIN = 1.0  # standard errors by which a wider disk must beat a smaller one's S/N
PROFILE_FLOOR = 0.02  # the disk ends where the Gaussian core falls to this fraction
PROFILE_FIT_ABOVE = 0.1  # rings above this fraction of the centre enter the fit
ANNULUS_GAP = 1.0  # pixels between the disk and the annulus
ANNULUS_PIXELS = 120.0  # area of the background annulus
APERTURE_MIN_ISIG = 10.0  # strong peaks of the aperture rule
APERTURE_MIN_PEAKS = 50
APERTURE_MIN_CRYSTALS = 10
ENRICH_RADIUS = 2  # half-width in pixels of the box around a prediction


@torch.no_grad()
def disk_overlap_counts(
    positions: Tensor,
    radius_px: float | Tensor,
    panels: Tensor | None = None,
) -> Tensor:
    # Per centre: disk pixels shared with another disk on its panel; radius () or (N,)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape (N, 2)")
    device = positions.device
    radius = torch.as_tensor(radius_px, dtype=torch.float32, device=device)
    radius = radius.expand(len(positions)) if radius.ndim == 0 else radius
    if len(radius) and (not bool(torch.isfinite(radius).all()) or radius.min() <= 0):
        raise ValueError("integration radius must be finite and positive")
    centre = positions.round().long()
    r_max = float(radius.max()) if len(radius) else 1.0
    dr, dc, r2 = _stamp_offsets(math.ceil(r_max), device)
    disk = r2[None] <= radius[:, None] ** 2
    pr = centre[:, 0, None] + dr
    pc = centre[:, 1, None] + dc
    covered = torch.zeros(pr.shape, dtype=torch.long, device=device)
    far = 1 << 40
    for start in range(0, len(centre), 512):
        block = centre[start : start + 512]
        d2 = (block[:, None] - centre[None]).square().sum(-1)
        reach = (radius[start : start + 512, None] + radius[None]) ** 2
        row = torch.arange(len(block), device=device)
        d2[row, start + row] = far  # ignore self-distance
        if panels is not None:
            d2.masked_fill_(panels[start : start + 512, None] != panels[None], far)
        i, j = (d2 <= reach).nonzero(as_tuple=True)
        if len(i):
            i = i + start
            inside = (pr[i] - centre[j, 0, None]) ** 2 + (
                pc[i] - centre[j, 1, None]
            ) ** 2 <= radius[j, None] ** 2
            covered.index_add_(0, i, (inside & disk[i]).long())
    return ((covered > 0) & disk).sum(1)


@torch.no_grad()
def nearest_neighbour_distance(positions: Tensor) -> Tensor:
    # Distance (px) from each position to its closest other one
    out = positions.new_full((len(positions),), float("inf"))
    for start in range(0, len(positions), 512):
        d2 = (positions[start : start + 512, None] - positions[None]).square().sum(-1)
        row = torch.arange(len(d2), device=positions.device)
        d2[row, start + row] = float("inf")
        out[start : start + 512] = d2.amin(1).sqrt()
    return out


@torch.no_grad()
def ring_sums(
    excess: Tensor,
    positions: Tensor,
    pixel_valid: Tensor | None = None,
    max_radius: int = 16,
    squares: bool = False,
) -> tuple[Tensor, Tensor, Tensor | None]:
    # Per peak and rounded radius: excess sum, valid-pixel count, optional squares sum
    n_pk = len(positions)
    if n_pk == 0:
        z = excess.new_zeros(0, max_radius + 1)
        return z, z.clone(), (z.clone() if squares else None)
    off = torch.arange(-max_radius, max_radius + 1, device=excess.device)
    dr, dc = torch.meshgrid(off, off, indexing="ij")
    dr = dr.flatten()
    dc = dc.flatten()
    rbin = torch.sqrt((dr * dr + dc * dc).to(excess.dtype)).round().long()
    inside = rbin <= max_radius
    centre = positions.round().long()
    rr = centre[:, 0, None] + dr
    cc = centre[:, 1, None] + dc
    ok = (
        inside & (rr >= 0) & (rr < excess.shape[0]) & (cc >= 0) & (cc < excess.shape[1])
    )
    flat = rr.clamp(0, excess.shape[0] - 1) * excess.shape[1] + cc.clamp(
        0, excess.shape[1] - 1
    )
    if pixel_valid is not None:
        ok &= pixel_valid.flatten()[flat]
    # ok already excludes stamp corners beyond max_radius, so the clamp is safe
    index = rbin.clamp(0, max_radius).expand_as(flat)
    values = torch.where(ok, excess.flatten()[flat], 0.0)

    def gather(v: Tensor) -> Tensor:
        out = excess.new_zeros(n_pk, max_radius + 1)
        return out.scatter_add_(1, index, v.to(out.dtype))

    return (
        gather(values),
        gather(ok.to(excess.dtype)),
        (gather(values * values) if squares else None),
    )


def _ring_pixel_counts(max_radius: int, device) -> Tensor:
    off = torch.arange(-max_radius, max_radius + 1, device=device)
    dr, dc = torch.meshgrid(off, off, indexing="ij")
    rbin = torch.sqrt((dr * dr + dc * dc).float()).round().long().flatten()
    return torch.bincount(rbin[rbin <= max_radius], minlength=max_radius + 1).float()


def snr_disk_radius(profile: Tensor, r_max: float) -> float:
    # Radius k + 0.5 that maximises background-limited S/N, cumsum(p n) / sqrt(cumsum n)
    p = profile.detach().float()
    p = (p - p.min()).clamp_min(0.0)
    n = _ring_pixel_counts(len(p) - 1, p.device)
    s = torch.cumsum(p * n, 0)
    npx = torch.cumsum(n, 0)
    snr = s / npx.sqrt()
    k_max = max(1, min(len(p) - 1, int(math.floor(r_max - 0.5))))
    k = int(torch.argmax(snr[1 : k_max + 1])) + 1
    return k + 0.5


def radius_by_shell(
    sums: Tensor,
    counts: Tensor,
    squares: Tensor,
    base: float,
) -> list[float]:
    """The disk radius (px) of each |q| shell from its stacked profile.

    A shell's disk is the smallest one whose background-limited S/N is within 2%
    of the best disk's, or falls short of it by at most ``SHELL_Z_GAIN`` standard
    errors of the difference (the one-standard-error rule).
    """
    k_max, z_min = SHELL_K_MAX, SHELL_Z_MIN
    n_ring = _ring_pixel_counts(sums.shape[1] - 1, sums.device)
    out, r = [], float(base)
    for s, c, sq in zip(sums.double(), counts.double(), squares.double()):
        p = s / c.clamp_min(1.0)
        se2 = (sq / c.clamp_min(1.0) - p * p).clamp_min(0.0) / c.clamp_min(1.0)
        p = p - p[k_max + 2 :].mean()  # baseline from the rings beyond k_max + 1
        S = torch.cumsum(p * n_ring, 0)[1 : k_max + 1]
        V = torch.cumsum(se2 * n_ring * n_ring, 0)[1 : k_max + 1]
        N = torch.cumsum(n_ring.to(S), 0)[1 : k_max + 1]
        snr = S / N.sqrt()
        if float(snr.max()) > 0:  # r is kept without positive stacked signal
            b = int(snr.argmax())
            # sd of snr[b] - snr[j]: S[j] enters both, the rings past j only snr[b]
            sd = (
                V * (N[b].rsqrt() - N.rsqrt()) ** 2
                + (V[b] - V).clamp_min(0.0) / N[b]
            ).sqrt()
            close = (snr >= 0.98 * snr[b]) | (snr[b] - snr <= SHELL_Z_GAIN * sd)
            k = int(torch.nonzero(close)[0])
            if float(S[k]) > z_min * math.sqrt(float(V[k])):
                r = max(r, k + 1.5)
        out.append(r)
    return out


def annulus_for_disk(r: Tensor, base) -> tuple[Tensor, Tensor, Tensor]:
    r_in = torch.clamp(r + 1.0, min=base[1])
    # r_out keeps the base annulus area
    return r, r_in, (r_in * r_in + base[2] ** 2 - base[1] ** 2).sqrt()


def radii_from_profile(
    profile: Tensor,
    snr: bool = False,
) -> tuple[float, float, float] | None:
    # (r_sig, r_in, r_out) in px, or None for a flat or invalid profile
    floor, fit_above = PROFILE_FLOOR, PROFILE_FIT_ABOVE
    p = profile.detach().float()
    p = p - p.min()
    centre = float(p[0])
    if not math.isfinite(centre) or centre <= 0.0:
        return None
    r_sig = None
    ok = (p >= fit_above * centre) & (p > 0)
    failed = (~ok).nonzero()
    n = int(failed[0, 0]) if len(failed) else len(p)
    if n >= 3:
        # Gaussian core: log p is linear in r^2; r_sig is where it falls to floor
        x = torch.arange(n, device=p.device, dtype=p.dtype) ** 2
        y = torch.log(p[:n])
        dx = x - x.mean()
        denom = float((dx * dx).sum())
        if denom > 0.0:
            slope = float((dx * (y - y.mean())).sum()) / denom
            if slope < 0.0:
                sigma = math.sqrt(-1.0 / (2.0 * slope))
                r_sig = sigma * math.sqrt(-2.0 * math.log(floor))
    if r_sig is None:
        below = (p <= floor * centre).nonzero()
        if not len(below):
            return None
        r_sig = float(below[0, 0])
    if not math.isfinite(r_sig):
        return None
    r_sig = min(max(r_sig, 1.0), float(len(p) - 1))
    r_in = r_sig + ANNULUS_GAP
    r_out = math.sqrt(r_in * r_in + ANNULUS_PIXELS / math.pi)  # annulus area
    if snr:
        # Only the signal disk shrinks; the annulus still starts beyond the 2% radius
        r_sig = min(r_sig, snr_disk_radius(profile, r_sig))
    return r_sig, r_in, r_out


@torch.no_grad()
def choose_aperture(
    sums: Tensor,
    squares: Tensor,
    counts: Tensor,
    q: Tensor,
    frame: Tensor,
    radii_snr: tuple[float, float, float],
    radii_flux: tuple[float, float, float],
    adu_per_photon: float = 1.0,
    tolerance: float = 0.02,
    nn_dist: Tensor | None = None,
) -> tuple[str, dict]:
    # ("snr" | "flux", diagnostics); see docs/overview/indexing.md, Integration aperture
    r_snr, r_flux = radii_snr[0], radii_flux[0]
    diag = dict(r_snr=float(r_snr), r_flux=float(r_flux), n_peaks=len(sums), n=0)
    if r_snr >= r_flux:
        return "flux", dict(diag, reason="snr disk is the flux disk")
    k_s, k_f = int(math.floor(r_snr)), int(round(r_flux))
    k_in, k_out = int(math.ceil(radii_flux[1])), int(math.floor(radii_flux[2]))
    k_out = min(k_out, sums.shape[1] - 1)
    sums, squares, counts = sums.float(), squares.float(), counts.float()
    n_ann = counts[:, k_in : k_out + 1].sum(1)
    s_ann = sums[:, k_in : k_out + 1].sum(1)
    bg = s_ann / n_ann.clamp_min(1)
    bgvar = (squares[:, k_in : k_out + 1].sum(1) - s_ann * bg) / (n_ann - 1).clamp_min(
        1
    )
    n_s, n_f = counts[:, : k_s + 1].sum(1), counts[:, : k_f + 1].sum(1)
    i_s = sums[:, : k_s + 1].sum(1) - n_s * bg
    i_f = sums[:, : k_f + 1].sum(1) - n_f * bg
    shot = i_s.clamp_min(0) * adu_per_photon
    v_s = n_s * bgvar * (1 + n_s / n_ann.clamp_min(1)) + shot
    v_f = (
        n_f * bgvar * (1 + n_f / n_ann.clamp_min(1)) + i_f.clamp_min(0) * adu_per_photon
    )

    # cov(i_s, i_f): the snr disk lies inside the flux disk and both subtract bg
    cov = n_s * bgvar * (1 + n_f / n_ann.clamp_min(1)) + shot
    strong = (n_ann >= MIN_ANNULUS_PIXELS) & (i_s > 0) & (i_f > 0) & (v_f > 0)
    strong &= i_f / v_f.clamp_min(1e-12).sqrt() >= APERTURE_MIN_ISIG
    diag["n_strong"] = int(strong.sum())
    if nn_dist is not None:
        strong &= nn_dist.to(strong.device) >= 2 * r_flux + 1
    diag["n"] = int(strong.sum())
    usable = (n_ann >= MIN_ANNULUS_PIXELS) & (i_s > 0) & (i_f > 0) & (v_f > 0)
    if nn_dist is not None:
        usable &= nn_dist.to(usable.device) >= 2 * r_flux + 1
    q2 = q.float().to(usable.device) ** 2
    outer = usable & (q2 >= q2[usable].median()) if usable.any() else usable
    isig = i_f / v_f.clamp_min(1e-12).sqrt()
    if outer.any():
        outer &= isig <= isig[outer].median()
    rel_f, rel_s = (v_f / i_f**2)[outer], (v_s / i_s**2)[outer]
    if diag["n"] < APERTURE_MIN_PEAKS:
        return "snr", dict(diag, reason="too few strong peaks")
    i_s, i_f, v_s, v_f, cov = (t[strong] for t in (i_s, i_f, v_s, v_f, cov))
    f = i_s / i_f  # captured fraction
    y = torch.log(f)
    # Delta-method inverse variance of log f
    w = f * f / ((v_s - 2 * f * cov + f * f * v_f) / (i_f * i_f)).clamp_min(1e-12)
    x = q.float()[strong] ** 2
    diag["f_mean"] = float(f.mean())
    order = torch.argsort(x)
    n_bin = max(3, min(8, len(x) // 20))
    edges = [(i * len(x)) // n_bin for i in range(n_bin + 1)]
    bx, by = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = order[lo:hi]
        bx.append(float((w[sel] * x[sel]).sum() / w[sel].sum()))
        by.append(float((w[sel] * y[sel]).sum() / w[sel].sum()))
    bx_t, by_t = x.new_tensor(bx), x.new_tensor(by)
    pos = torch.bucketize(x, bx_t).clamp(1, len(bx) - 1)
    x0, x1, y0, y1 = bx_t[pos - 1], bx_t[pos], by_t[pos - 1], by_t[pos]
    common = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    span = float(torch.quantile(x, 0.9) - torch.quantile(x, 0.5))
    diag["common_trend"] = by[-1] - by[len(by) // 2]
    y = y - common  # a trend common to all crystals is absorbed by an overall B

    # per-crystal weighted regression of the residual log f on |q|^2
    crystal, c_idx = torch.unique(frame[strong], return_inverse=True)
    J = len(crystal)

    def acc(v: Tensor) -> Tensor:
        return torch.zeros(J, dtype=x.dtype, device=x.device).index_add_(0, c_idx, v)

    sw, swx, swy = acc(w), acc(w * x), acc(w * y)
    xm, ym = swx / sw, swy / sw
    sxx = acc(w * x * x) - sw * xm * xm
    sxy = acc(w * x * y) - sw * xm * ym
    syy = acc(w * y * y) - sw * ym * ym
    n_j = acc(torch.ones_like(w))
    ok = (n_j >= 3) & (sxx > 0)
    diag["n_crystals"] = int(ok.sum())
    if diag["n_crystals"] < APERTURE_MIN_CRYSTALS:
        return "snr", dict(diag, reason="too few crystals with enough peaks")
    b = (sxy / sxx)[ok]
    var_b = (1.0 / sxx)[ok]

    # per-reflection scatter beyond the noise model (sub-pixel centring, shape)
    chi2_within = float(((syy - sxy * sxy / sxx)[ok]).sum() / (n_j[ok] - 2).sum())
    var_b = var_b * max(chi2_within, 1.0)
    b_mean = float((b / var_b).sum() / (1.0 / var_b).sum())
    dof = diag["n_crystals"] - 1
    dev = (b - b_mean) ** 2 / var_b

    # 0.995 and 1.90 are the mean and variance of min(chi2_1, 9)
    capped = dev.clamp_max(9.0)
    excess = max(float(capped.mean()) / 0.995 - 1.0, 0.0) * float(var_b.median())
    diag.update(
        chi2_within=chi2_within,
        residual_trend=b_mean * span,
        crystal_spread=math.sqrt(excess) * span,
        spread_z=(float(capped.sum()) - 0.995 * len(dev)) / math.sqrt(1.90 * len(dev)),
        max_dev=float(dev.max()),
        plain_chi2_red=float(dev.sum()) / dof,
    )
    if diag["crystal_spread"] >= tolerance and diag["spread_z"] >= 3.0:
        # flux only if its noise stays below the snr disk's noise plus that spread
        ratio = rel_f / (rel_s + diag["crystal_spread"] ** 2)
        diag["noise_ratio"] = float(ratio.median()) if len(ratio) else 0.0
        if diag["noise_ratio"] < 1.0:
            return "flux", dict(
                diag,
                reason="captured fraction's resolution trend differs between crystals",
            )
        return "snr", dict(
            diag, reason="flux disk's background noise outweighs the crystal spread"
        )
    return "snr", dict(
        diag, reason="captured fraction's resolution trend is common to all crystals"
    )


@lru_cache(maxsize=8)
def _stamp_offsets(extent: int, device) -> tuple[Tensor, Tensor, Tensor]:
    off = torch.arange(-extent, extent + 1, device=device)
    dr, dc = torch.meshgrid(off, off, indexing="ij")
    dr = dr.flatten()
    dc = dc.flatten()
    return dr, dc, dr**2 + dc**2


def sum_variance(weights: Tensor, var: Tensor, extent: int, rho=()) -> Tensor:
    """Variance of ``sum_p w_p x_p`` over each of N square stamps.

    ``weights`` and ``var`` are (N, S*S), row-major over the (2 extent + 1)^2
    stamp of :func:`_stamp_offsets`. ``rho`` holds ``((dy, dx), r)`` pairs: the
    correlation of a pixel with its neighbour at (dy, dx), and so at (-dy, -dx).
    """
    s = weights * var.clamp_min(0.0).sqrt()
    total = (s * s).sum(1)
    S = 2 * extent + 1
    s2 = s.view(-1, S, S)
    for (dy, dx), r in rho:
        if not r:
            continue
        i0, i1 = max(0, -dy), S - max(0, dy)
        j0, j1 = max(0, -dx), S - max(0, dx)
        pairs = s2[:, i0:i1, j0:j1] * s2[:, i0 + dy : i1 + dy, j0 + dx : j1 + dx]
        total = total + 2.0 * float(r) * pairs.sum((1, 2))
    return total


@lru_cache(maxsize=8)
def _annulus_kernel(inner: int, outer: int, dtype, device) -> Tensor:
    k = torch.ones((1, 1, 2 * outer + 1, 2 * outer + 1), dtype=dtype, device=device)
    k[..., outer - inner : outer + inner + 1, outer - inner : outer + inner + 1] = 0.0
    return k


def local_coefficient(weight: Tensor, mask: Tensor, inner: int, outer: int) -> Tensor:
    """``w / count`` (H, W): what one pixel of a pixel's local annulus weighs in that
    pixel's model background."""
    m = mask.to(weight.dtype)[None, None]

    def box(r: int) -> Tensor:
        return (
            torch.nn.functional.avg_pool2d(
                m, 2 * r + 1, stride=1, padding=r, count_include_pad=True
            )
            * (2 * r + 1) ** 2
        )

    count = (box(outer) - box(inner))[0, 0].clamp_min(1.0)
    return weight.reshape(mask.shape) / count


def model_background_variance(
    use: Tensor,
    centre: Tensor,
    fid: Tensor,
    extent: int,
    disk_extent: int,
    var: Tensor,
    var_scale2: float = 1.0,
    rho=(),
    read: Tensor | None = None,
    local_coef: Tensor | None = None,
    local_mask: Tensor | None = None,
    local_radii: tuple[int, int] = (4, 9),
    chunk: int = 8192,
) -> tuple[Tensor, Tensor]:
    """``A``, the noise model's variance of a disk sum less the model background
    under it, and its photon part, (N,) each."""
    N = use.shape[0]
    F, H, W = var.shape
    dt, dev = var.dtype, var.device
    if N == 0:
        e = var.new_zeros(0)
        return e, e
    inner, outer = local_radii
    local = local_coef is not None and local_mask is not None
    Ed = min(int(disk_extent), int(extent))
    E2 = Ed + (outer if local else 0)
    S, Sd, S2 = 2 * extent + 1, 2 * Ed + 1, 2 * E2 + 1
    c0 = extent - Ed
    disk = use.view(N, S, S)[:, c0 : c0 + Sd, c0 : c0 + Sd].to(dt)
    pad = E2 - Ed
    dr, dc, _ = _stamp_offsets(E2, dev)
    flat_var = var.reshape(-1)
    kernel = _annulus_kernel(inner, outer, dt, dev) if local else None
    out_a, out_p = [], []
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        d = torch.nn.functional.pad(disk[lo:hi], (pad, pad, pad, pad)).reshape(
            hi - lo, S2 * S2
        )
        rr = centre[lo:hi, 0, None] + dr
        cc = centre[lo:hi, 1, None] + dc
        inb = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        pix = rr.clamp(0, H - 1) * W + cc.clamp(0, W - 1)
        v = torch.where(inb, flat_var[fid[lo:hi, None] * (H * W) + pix], 0.0) / float(
            var_scale2
        )
        weights = d
        if local:
            src = d * torch.where(inb, local_coef.reshape(-1)[pix].to(dt), 0.0)
            spread = torch.nn.functional.conv2d(
                src.view(-1, 1, S2, S2), kernel, padding=outer
            ).view(hi - lo, -1)
            weights = d - spread * (inb & local_mask.reshape(-1)[pix]).to(dt)
        a = sum_variance(weights, v, E2, rho)
        if read is None:
            p = a
        else:
            photon = (v - torch.where(inb, read.reshape(-1)[pix].to(dt), 0.0)).clamp_min(
                0.0
            )
            p = sum_variance(weights, photon, E2, rho)
        out_a.append(a)
        out_p.append(p)
    return torch.cat(out_a), torch.cat(out_p)


@torch.no_grad()
def integrate_rings(
    pred_positions: Tensor,
    excess: Tensor,
    var: Tensor,
    mean: Tensor | None = None,
    pixel_valid: Tensor | None = None,
    adu_per_photon: float = 1.0,
    n_bg: float | None = None,
    *,
    radii: tuple[float, float, float],
    var_scale2: float = 1.0,
    rho=(),
    read: Tensor | None = None,
    local_coef: Tensor | None = None,
    local_mask: Tensor | None = None,
    local_radii: tuple[int, int] = (4, 9),
) -> tuple[Tensor, ...]:
    """Disk-minus-annulus intensities of the reflections at ``pred_positions``.

    ``sigma`` is the noise model's: the variance of the disk sum less ``n / nb``
    times the annulus sum, from ``var / var_scale2`` with neighbour correlations
    ``rho``, plus ``adu_per_photon`` times the positive intensity. The last two
    outputs are ``model_var`` and its photon part ``model_var_photon``.
    """
    if mean is None:
        raise ValueError("circular integration requires the background mean image")
    positions = pred_positions
    if not len(positions):
        empty = excess.new_empty(0)
        return (positions, empty, empty) + (empty,) * 8
    # Disk minus annulus on the raw frame; see docs/overview/indexing.md, Integration
    raw = excess + mean
    # each radius is a scalar or one value per centre
    r_disk, r_in, r_out = (
        torch.as_tensor(r, dtype=raw.dtype, device=raw.device).reshape(-1, 1)
        for r in radii
    )
    # One (2 ceil(r_out) + 1)^2 stamp per centre; radius holds squared offsets
    extent = math.ceil(float(r_out.max()))
    dr, dc, radius = _stamp_offsets(extent, raw.device)
    center = positions.round().long()
    rr = center[:, 0, None] + dr
    cc = center[:, 1, None] + dc
    ok = (rr >= 0) & (rr < raw.shape[0]) & (cc >= 0) & (cc < raw.shape[1])
    flat = rr.clamp(0, raw.shape[0] - 1) * raw.shape[1] + cc.clamp(0, raw.shape[1] - 1)
    if pixel_valid is not None:
        ok &= pixel_valid.flatten()[flat]
    pixels = raw.flatten()[flat]
    bgmask = ok & (radius >= r_in**2) & (radius <= r_out**2)
    nb = bgmask.sum(1)
    background = torch.where(bgmask, pixels, 0).sum(1) / nb.clamp_min(1)
    net = pixels - background[:, None]
    disk = (radius <= r_disk**2).expand_as(ok)
    use = ok & disk
    # A pixel inside several disks counts only for its nearest centre
    unique, inverse = torch.unique(flat.flatten(), return_inverse=True)
    inverse = inverse.reshape_as(flat)
    distance = (rr - positions[:, 0, None]) ** 2 + (cc - positions[:, 1, None]) ** 2
    nearest = torch.full_like(unique, float("inf"), dtype=raw.dtype)
    nearest.scatter_reduce_(
        0,
        inverse.flatten(),
        torch.where(use, distance, float("inf")).flatten(),
        reduce="amin",
    )
    wins = use & (distance <= nearest[inverse] + 1e-6)
    # break ties between equidistant centres by lowest index
    cid = torch.arange(len(positions), device=raw.device)[:, None].expand_as(flat)
    owner = torch.full_like(unique, len(positions))
    owner.scatter_reduce_(
        0,
        inverse.flatten(),
        torch.where(wins, cid, len(positions)).flatten(),
        reduce="amin",
    )
    use = wins & (owner[inverse] == cid)
    n = use.sum(1)
    intensity = torch.where(use, net, 0).sum(1)
    pixel_var = var.flatten()[flat]
    # the noise model's variance of the disk sum less n/nb times the annulus sum
    weights = use.to(raw.dtype) - torch.where(
        nb > 0, n / nb.clamp_min(1), 0.0
    ).to(raw.dtype)[:, None] * bgmask.to(raw.dtype)
    totalvar = sum_variance(weights, pixel_var / float(var_scale2), extent, rho)
    totalvar = totalvar + intensity.clamp_min(0) * adu_per_photon
    sigma = totalvar.clamp_min(1e-12).sqrt()
    sigma = torch.where(n > 0, sigma, torch.zeros_like(sigma))
    model_var_sum = torch.where(use, pixel_var, torch.zeros_like(pixels)).sum(1)
    model_var, model_var_photon = model_background_variance(
        use,
        center,
        torch.zeros(len(positions), dtype=torch.long, device=raw.device),
        extent,
        math.ceil(float(r_disk.max())),
        var.reshape(1, *raw.shape),
        var_scale2,
        rho,
        read,
        local_coef,
        local_mask,
        local_radii,
    )
    peak = torch.where(use, net, float("-inf")).amax(1)
    peak = torch.where(torch.isfinite(peak), peak, 0)
    bg_model = torch.where(use, mean.flatten()[flat], torch.zeros_like(pixels)).sum(1)
    if n_bg is not None and n_bg > 0:
        bg_model_var = model_var_sum * n / float(n_bg)
    else:
        bg_model_var = torch.zeros_like(model_var_sum)
    # pixels of the nominal disk lost to the mask or the frame edge
    n_masked = (disk & ~ok).sum(1)
    return (
        positions,
        intensity,
        sigma,
        peak,
        background,
        n,
        bg_model,
        bg_model_var,
        n_masked,
        model_var,
        model_var_photon,
    )


@torch.no_grad()
def falloff_resolution_limit(
    q_nm: Tensor,
    isig: Tensor,
    target: float = 1.0,
    nbins: int = 10,
    min_refl: int = 40,
) -> float | None:
    # |q| (nm^-1) where the shell-mean I/sigma first falls below target
    n = int(q_nm.shape[0])
    if n < min_refl:
        return None
    order = torch.argsort(q_nm)
    qs = q_nm[order].tolist()
    iss = isig[order].tolist()
    bq: list[float] = []
    bm: list[float] = []
    for i in range(nbins):
        lo = (i * n) // nbins
        hi = ((i + 1) * n) // nbins
        if hi <= lo:
            continue
        seg = qs[lo:hi]  # already sorted by |q|
        bq.append(seg[len(seg) // 2])
        bm.append(sum(iss[lo:hi]) / (hi - lo))
    if not bq:
        return None
    if bm[0] < target:  # first shell already below target: the peak limit applies
        return None
    for i in range(1, len(bm)):
        if bm[i] < target:
            f = (bm[i - 1] - target) / (bm[i - 1] - bm[i])
            return bq[i - 1] + f * (bq[i] - bq[i - 1])
    return qs[-1]  # data-limited: never crosses target


def unexplained_signal_p(intensity: Tensor, sigma: Tensor, use: Tensor) -> float:
    # one-sided p of sum(I/sigma)/sqrt(n) over `use`: ~N(0, 1) for a chance lattice
    n = int(use.sum())
    if n == 0:
        return 0.0
    z = float((intensity[use] / sigma[use]).sum()) / math.sqrt(n)
    return 0.5 * math.erfc(z / math.sqrt(2.0))


@torch.no_grad()
def spot_enrichment(
    positions: Tensor,
    excess: Tensor,
    var: Tensor,
    z_threshold: float,
    pixel_valid: Tensor | None = None,
) -> tuple[int, float, float]:
    # (n_bright, enrichment, Poisson tail p); see indexing.md, The enrichment gate
    if positions.shape[0] == 0:
        return 0, 0.0, 1.0
    z = excess / var.clamp_min(1e-12).sqrt()
    if pixel_valid is not None:
        z = torch.where(pixel_valid, z, z.new_full((), float("-inf")))
    zmax = torch.nn.functional.max_pool2d(
        z[None, None],
        kernel_size=2 * ENRICH_RADIUS + 1,
        stride=1,
        padding=ENRICH_RADIUS,
    )[0, 0]
    bright = zmax > z_threshold
    valid = pixel_valid if pixel_valid is not None else torch.ones_like(bright)
    centre = torch.round(positions).to(torch.long)
    r = centre[:, 0].clamp(0, z.shape[0] - 1)
    c = centre[:, 1].clamp(0, z.shape[1] - 1)
    keep = valid[r, c]
    # Stacked so the four counts cost one device-to-host sync
    bright_valid, valid_total, keep_total, bright_keep = torch.stack(
        [
            (bright & valid).sum(),
            valid.sum(),
            keep.sum(),
            (bright[r, c] & keep).sum(),
        ]
    ).tolist()
    p = bright_valid / max(valid_total, 1.0)  # background bright-rate
    n_keep = max(keep_total, 1.0)
    n_bright = int(bright_keep)
    enrichment = (
        (n_bright / n_keep) / p if p > 0.0 else float(n_bright > 0) * float("inf")
    )

    lam = n_keep * p
    if n_bright == 0:
        p_value = 1.0
    elif lam <= 0.0:
        p_value = 0.0
    else:
        # P(X >= k) for X ~ Poisson(lam) is the regularised lower gamma P(k, lam)
        k = torch.tensor(float(n_bright), dtype=torch.float32)
        p_value = float(
            torch.special.gammainc(k, torch.tensor(lam, dtype=torch.float32))
        )
    return n_bright, enrichment, p_value

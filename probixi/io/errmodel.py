"""Per-reflection error model of a probixi database.

For ``y = intensity + n_pixels * background - background_model``, the disk sum less
the model background (ADU), and ``S`` the signal in the disk (ADU)::

    Var(y | S) = err_a + err_b S

``err_a`` is the variance at zero signal: the disk's summed per-pixel variance
(``background_model_var * bg_annulus_pixels / n_pixels``) times factors, the
robust variance of ``y`` over it on unmasked reflections :data:`REF_OFFSET` past
their crystal's limit: one per disk size and one per distance band to a panel
edge, by edge kind.
A sum of per-pixel variances leaves out the covariance of pixels that move
together, which is what the edge factors pick up. ``err_b`` is ADU per signal
photon. A relative variance of the signal (a term in ``S^2``) is not recorded: it
has the form of the scale error, which the merging program fits. The
distribution is the deviance-scaled Poisson of TorchSX with that variance
(:data:`FAMILY`).

``error_model`` records the fit and, in ``heldout``, its check on held-out frames
(factors fitted on one half of the frames, the other half scored);
``error_model_cells`` the factors.
"""

from __future__ import annotations

import json
from statistics import NormalDist
from typing import Optional

import numpy as np

from .db import (
    MODEL_VAR_ALPHA,
    MODEL_VAR_MIN_OBS,
    MODEL_VAR_SAMPLE,
    MODEL_VAR_SEED,
    _probixi_version,
)
from .geometry import parse_axis_vector, parse_geometry

__all__ = ["FAMILY", "EDGE_BANDS", "SHARED_GAP", "calibrate_error_model", "edge_kinds"]

#: distribution of y given S that err_a, err_b parameterise
FAMILY = "poisson_deviance"
#: band edges (px) of the distance from the predicted centre to the nearest panel
#: edge row; at the last edge and beyond a reflection is interior
EDGE_BANDS = (0.0, 3.0, 5.0, 7.0, 9.0)
#: an edge with another panel within this many pixels beyond it is shared
SHARED_GAP = 4
#: margin (nm^-1) past a crystal's limit that keeps its signal out of the reference
REF_OFFSET = 1.0
_SIDES = ("min_ss", "max_ss", "min_fs", "max_fs")
#: tail probabilities, each side, of the held-out check
_TAILS = (1e-3, 1e-5)


def edge_kinds(conn, gap: int = SHARED_GAP) -> dict[tuple[str, str], str]:
    """Kind of each panel edge: ``{free,shared}_{ss,fs}``, or ``edge_{ss,fs}``.

    An edge is shared when another panel lies within ``gap`` pixels beyond it
    (the geometry stored in ``geometry.geometry_file``), free otherwise; ``ss``
    edges are the ``min_ss``/``max_ss`` sides. Without a readable geometry the
    kind says only the direction.
    """
    panels = conn.execute(
        "SELECT name, min_fs, max_fs, min_ss, max_ss FROM panels"
    ).fetchall()
    row = conn.execute("SELECT geometry_file FROM geometry LIMIT 1").fetchone()
    lab = {}
    try:
        geom = parse_geometry(row[0]) if row and row[0] else None
        for name, d in (geom.panels if geom else {}).items():
            fs, ss = parse_axis_vector(d.get("fs")), parse_axis_vector(d.get("ss"))
            if fs and ss:
                lab[str(name)] = (
                    np.array([d["corner_x"], d["corner_y"]], dtype=np.float32),
                    np.array([fs, ss], dtype=np.float32).T,
                    int(d["max_fs"]) - int(d["min_fs"]) + 1,
                    int(d["max_ss"]) - int(d["min_ss"]) + 1,
                )
    except (
        Exception
    ):  # noqa: BLE001 - an unreadable geometry leaves the kinds by direction
        lab = {}

    def covered(xy, skip):
        for name, (corner, m, w, h) in lab.items():
            if name == skip:
                continue
            u, v = np.linalg.solve(m, xy - corner)
            if -0.5 <= u <= w - 0.5 and -0.5 <= v <= h - 0.5:
                return True
        return False

    out = {}
    for name, *_ in panels:
        name = str(name)
        for side in _SIDES:
            axis = side[-2:]
            if name not in lab:
                out[name, side] = f"edge_{axis}"
                continue
            corner, m, w, h = lab[name]
            hits = 0
            for t in np.linspace(0.1, 0.9, 5, dtype=np.float32):
                u, v = {
                    "min_ss": (t * (w - 1), -gap),
                    "max_ss": (t * (w - 1), h - 1 + gap),
                    "min_fs": (-gap, t * (h - 1)),
                    "max_fs": (w - 1 + gap, t * (h - 1)),
                }[side]
                hits += covered(corner + m @ np.array([u, v], dtype=np.float32), name)
            out[name, side] = f"{'shared' if hits >= 3 else 'free'}_{axis}"
    return out


def _band_sql(d: str) -> str:
    cases = " ".join(f"WHEN {d} < {hi} THEN {i}" for i, hi in enumerate(EDGE_BANDS[1:]))
    return f"CASE {cases} END"


# rowid, nearest edge kind and band (NULL: interior or no panel) of every reflection
_CELLS_SQL = """
    SELECT s.rid, CASE WHEN s.band IS NULL THEN NULL ELSE k.kind END AS kind, s.band
    FROM (
        SELECT rid, panel, band,
               CASE WHEN a = d THEN 'min_ss' WHEN b = d THEN 'max_ss'
                    WHEN c = d THEN 'min_fs' ELSE 'max_fs' END AS side
        FROM (
            SELECT rid, panel, a, b, c, e, least(a, b, c, e) AS d,
                   {band} AS band
            FROM (
                SELECT r.rowid AS rid, r.panel,
                       r.ss - p.min_ss AS a, p.max_ss - r.ss AS b,
                       r.fs - p.min_fs AS c, p.max_fs - r.fs AS e
                FROM reflections r LEFT JOIN panels p ON r.panel = p.name
            )
        )
    ) AS s LEFT JOIN _errmodel_kinds k ON k.panel = s.panel AND k.side = s.side
"""


def _scale(im, v) -> Optional[float]:
    # robust variance of im / sqrt(v): the factor that calibrates v on a signal-free sample
    if im.size < MODEL_VAR_MIN_OBS:
        return None
    z = im / np.sqrt(v)
    s = 1.4826 * np.median(np.abs(z - np.median(z)))
    return float(s * s) if s > 0 else None


def _fit(im, v0, n_pix, kind, band):
    # factor per disk size on interior rows, then per (kind, band) on edge rows
    interior = band < 0
    pooled = _scale(im[interior], v0[interior])
    if pooled is None:
        return None
    disk = {}
    for n in np.unique(n_pix):
        m = interior & (n_pix == n)
        if m.sum() >= MODEL_VAR_MIN_OBS:
            k = _scale(im[m], v0[m])
            if k is not None:
                disk[int(n)] = (k, int(m.sum()))
    kd = _factors((pooled, disk, {}), n_pix, kind, band)
    edge = {}
    for kd_name in np.unique(kind[~interior]):
        for b in range(len(EDGE_BANDS) - 1):
            m = (kind == kd_name) & (band == b)
            if m.sum() >= MODEL_VAR_MIN_OBS:
                k = _scale(im[m], v0[m] * kd[m])
                if k is not None:
                    edge[str(kd_name), b] = (k, int(m.sum()))
    return pooled, disk, edge


def _factors(fit, n_pix, kind, band):
    pooled, disk, edge = fit
    sizes, inv = np.unique(n_pix, return_inverse=True)
    out = np.array([disk.get(int(n), (pooled,))[0] for n in sizes], np.float32)[inv]
    for (k, b), (f, _) in edge.items():
        out[(kind == k) & (band == b)] *= f
    return out


def _score(im, bg, var, gain):
    # deviance residuals of y under FAMILY with variance var (Gaussian where bg <= 0)
    lam = bg / gain
    n = (im + bg) / gain
    vph = var / gain**2
    pos = lam > 0
    safe = np.where(pos, lam, 1.0)
    # n log(n / lam) - (n - lam) through log1p, which float32 carries when n is near lam
    d = np.clip((n - lam) / safe, -1.0 + 1e-6, None)
    dev = np.where(
        pos,
        2.0 * np.where(n > 0, safe * ((1.0 + d) * np.log1p(d) - d), lam - n),
        0.0,
    )
    r = np.where(
        pos,
        np.sign(n - lam) * np.sqrt(np.clip(dev, 0.0, None) * safe / vph),
        (n - lam) / np.sqrt(vph),
    )
    out = {
        "n": int(r.size),
        "robust_var": (
            float((1.4826 * np.median(np.abs(r - np.median(r)))) ** 2)
            if r.size
            else None
        ),
    }
    for p in _TAILS:
        t = NormalDist().inv_cdf(1.0 - p)
        out[f"low_{p:g}"] = float(np.mean(r < -t) / p) if r.size else None
        out[f"high_{p:g}"] = float(np.mean(r > t) / p) if r.size else None
    return out


def calibrate_error_model(
    conn,
    *,
    signal_gain: Optional[float] = None,
    alpha: Optional[float] = MODEL_VAR_ALPHA,
    gap: int = SHARED_GAP,
    offset: float = REF_OFFSET,
) -> Optional[dict]:
    """Write ``err_a``, ``err_b`` and the ``error_model`` tables.

    Parameters
    ----------
    conn : duckdb.DuckDBPyConnection
        Writable connection to a probixi database.
    signal_gain : float, optional
        ADU per signal photon, ``err_b``. None takes ``integration.adu_per_photon``.
    alpha : float or None, default 1e-3
        Largest ``enrich_p`` of a reference lattice; None, or too few reference
        reflections under it, uses every lattice.
    gap : int, default :data:`SHARED_GAP`
        Pixels beyond an edge within which another panel makes it shared.
    offset : float, default :data:`REF_OFFSET`
        A reference reflection lies this far (nm^-1) past its crystal's limit.

    Returns
    -------
    dict or None
        The ``error_model`` row, or None when no reference could be fitted (the
        columns are then left as they were).
    """
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if not {"integration", "reflections", "crystals", "panels"} <= tables:
        return None
    row = conn.execute(
        "SELECT adu_per_photon, bg_annulus_pixels FROM integration LIMIT 1"
    ).fetchone()
    if row is None or not row[1] or row[1] <= 0:
        return None
    gain_db, n_bg = float(row[0] or 0.0), float(row[1])
    gain = float(signal_gain) if signal_gain else gain_db
    if not gain > 0:
        return None

    kinds = edge_kinds(conn, gap)
    conn.execute(
        "CREATE OR REPLACE TEMP TABLE _errmodel_kinds (panel VARCHAR, side VARCHAR, kind VARCHAR)"
    )
    if kinds:
        conn.executemany(
            "INSERT INTO _errmodel_kinds VALUES (?, ?, ?)",
            [(p, s, k) for (p, s), k in kinds.items()],
        )
    cells = _CELLS_SQL.format(band=_band_sql("d"))
    conn.execute(f"CREATE OR REPLACE TEMP TABLE _errmodel_cells AS {cells}")

    ref = None
    for a in (alpha, None) if alpha is not None else (None,):
        gate, params = ("", []) if a is None else ("AND c.enrich_p <= ?", [float(a)])
        ref = conn.execute(
            f"""
            SELECT im, bg, v0, n_pix, kind, band, half FROM (
                SELECT (r.intensity + r.n_pixels * r.background
                        - r.background_model)::FLOAT AS im,
                       r.background_model::FLOAT AS bg,
                       (r.background_model_var * ? / r.n_pixels)::FLOAT AS v0,
                       r.n_pixels AS n_pix, coalesce(x.kind, '') AS kind,
                       coalesce(x.band, -1) AS band, hash(r.frame_id) % 2 AS half
                FROM reflections r JOIN crystals c USING (crystal_id)
                JOIN _errmodel_cells x ON x.rid = r.rowid
                WHERE c.diffraction_limit_nm_inv > 0
                  AND r.resolution_nm_inv > c.diffraction_limit_nm_inv + ? {gate}
                  AND r.n_pixels > 0 AND r.background_model IS NOT NULL
                  AND r.background_model_var > 0
                  AND coalesce(r.n_masked, 0) = 0 AND coalesce(r.n_overlap, 0) = 0
            ) AS past_limit
            USING SAMPLE reservoir({MODEL_VAR_SAMPLE} ROWS) REPEATABLE ({MODEL_VAR_SEED})
            """,
            [n_bg, float(offset), *params],
        ).fetchnumpy()
        if ref["im"].size >= 2 * MODEL_VAR_MIN_OBS:
            break
    im, bg, v0 = (np.asarray(ref[k], dtype=np.float32) for k in ("im", "bg", "v0"))
    n_pix, band, half = (
        np.asarray(ref[k]).astype(np.int64) for k in ("n_pix", "band", "half")
    )
    kind = np.asarray(ref["kind"]).astype(str)

    # held-out check: fit on one half of the frames, score the other
    check = {}
    tr, te = half == 0, half == 1
    fit_tr = (
        _fit(im[tr], v0[tr], n_pix[tr], kind[tr], band[tr])
        if tr.any() and te.any()
        else None
    )
    if fit_tr is not None:
        single = v0[te] * fit_tr[0]
        cell = v0[te] * _factors(fit_tr, n_pix[te], kind[te], band[te])
        groups = {"all": np.ones(te.sum(), bool), "interior": band[te] < 0}
        for k in sorted(set(kind[te][band[te] >= 0])):
            groups[k] = (kind[te] == k) & (band[te] >= 0)
        for label, var in (("one_factor", single), ("cells", cell)):
            check[label] = {
                g: _score(im[te][m], bg[te][m], var[m], gain)
                for g, m in groups.items()
                if m.any()
            }
    fit = _fit(im, v0, n_pix, kind, band)
    if fit is None:
        conn.execute("DROP TABLE IF EXISTS _errmodel_cells")
        conn.execute("DROP TABLE IF EXISTS _errmodel_kinds")
        return None
    pooled, disk, edge = fit

    conn.execute(
        "CREATE OR REPLACE TABLE error_model_cells (term VARCHAR, n_pixels INTEGER, "
        "edge_kind VARCHAR, d_lo FLOAT, d_hi FLOAT, factor FLOAT, n_ref BIGINT)"
    )
    rows = [("pooled", None, None, None, None, pooled, int((band < 0).sum()))]
    rows += [("disk", n, None, None, None, k, m) for n, (k, m) in sorted(disk.items())]
    rows += [
        ("edge", None, kd, EDGE_BANDS[b], EDGE_BANDS[b + 1], k, m)
        for (kd, b), (k, m) in sorted(edge.items())
    ]
    conn.executemany("INSERT INTO error_model_cells VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    for col in ("err_a", "err_b"):
        conn.execute(f"ALTER TABLE reflections ADD COLUMN IF NOT EXISTS {col} FLOAT")
    conn.execute(f"""
        UPDATE reflections SET
            err_a = CASE WHEN reflections.n_pixels > 0 AND reflections.background_model_var >= 0
                         THEN reflections.background_model_var * {n_bg} / reflections.n_pixels
                              * f.factor END,
            err_b = CASE WHEN reflections.n_pixels > 0 THEN {gain} END
        FROM (
            SELECT x.rid, coalesce(kd.factor, {pooled}) * coalesce(ke.factor, 1.0) AS factor
            FROM _errmodel_cells x JOIN reflections r ON r.rowid = x.rid
            LEFT JOIN error_model_cells kd ON kd.term = 'disk' AND kd.n_pixels = r.n_pixels
            LEFT JOIN error_model_cells ke ON ke.term = 'edge' AND ke.edge_kind = x.kind
                 AND ke.d_lo = list_extract({list(EDGE_BANDS)}, x.band + 1)
        ) AS f
        WHERE reflections.rowid = f.rid
        """)
    conn.execute("DROP TABLE IF EXISTS _errmodel_cells")
    conn.execute("DROP TABLE IF EXISTS _errmodel_kinds")

    record = {
        "family": FAMILY,
        "y": "intensity + n_pixels * background - background_model (ADU)",
        "base": "background_model_var * bg_annulus_pixels / n_pixels",
        "signal_gain": gain,
        "signal_gain_source": (
            "argument" if signal_gain else "integration.adu_per_photon"
        ),
        "ref": "all" if a is None else "enrich_pass",
        "alpha": None if a is None else float(a),
        "offset_nm_inv": float(offset),
        "n_ref": int(im.size),
        "shared_gap_px": float(gap),
        "edge_kinds": json.dumps(
            {f"{p}/{s}": k for (p, s), k in sorted(kinds.items())}
        ),
        "heldout": json.dumps(check),
        "probixi_version": _probixi_version(),
    }
    conn.execute(_ERROR_MODEL_SCHEMA)
    conn.execute(
        f"INSERT INTO error_model ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
        list(record.values()),
    )
    return record


_ERROR_MODEL_SCHEMA = """
CREATE OR REPLACE TABLE error_model (
    family             VARCHAR,
    y                  VARCHAR,
    base               VARCHAR,
    signal_gain        FLOAT,
    signal_gain_source VARCHAR,
    ref                VARCHAR,
    alpha              FLOAT,
    offset_nm_inv      FLOAT,
    n_ref              BIGINT,
    shared_gap_px      FLOAT,
    edge_kinds         VARCHAR,
    heldout            VARCHAR,
    probixi_version    VARCHAR
)
"""

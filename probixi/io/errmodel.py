from __future__ import annotations

import json
import math
import warnings
from statistics import NormalDist
from typing import Optional

import numpy as np

from .db import (
    MODEL_VAR_ALPHA,
    MODEL_VAR_MIN_OBS,
    MODEL_VAR_SAMPLE,
    MODEL_VAR_SEED,
    _probixi_version,
    _robust_sd,
)

__all__ = ["FAMILY", "TOLERANCE", "calibrate_error_model"]

# Distribution of y given S that err_a, err_b parameterise (docs/overview/io.md)
FAMILY = "poisson_deviance"
# Largest relative disagreement at which a term keeps the noise model's value
TOLERANCE = 0.10
# Photon share spread (5-95%) the boxes need to separate read and photon parts
SHARE_SPREAD = 0.3
# Photon share in 95% of the boxes above which their scatter is the photon part's
PHOTON_DOMINATED = 0.9
# Boxes beyond this many sigma of the fit are left out of it
FIT_CLIP = 5.0
# Margin (nm^-1) past a crystal's limit for the reflections of the scatter check
REF_OFFSET = 1.0
_FIT_ITERS = 8
# Tail probabilities, each side, of the scatter check
_TAILS = (1e-3, 1e-5)


def _fit_ratio(y, a) -> Optional[float]:
    # k of y^2 = k a: WLS (weights 1 / a^2) over the values within FIT_CLIP sigma
    k = 1.0
    for _ in range(_FIT_ITERS):
        keep = y * y < FIT_CLIP**2 * k * a
        if keep.sum() < MODEL_VAR_MIN_OBS:
            return None
        new = float(np.mean(y[keep] ** 2 / a[keep]))
        if not (math.isfinite(new) and new > 0):
            return None
        done = abs(new - k) < 1e-6 * k
        k = new
        if done:
            break
    return k


def _fit_photon_ratio(y, a, ap) -> Optional[float]:
    # k_p of y^2 = k_r (a - ap) + k_p ap as _fit_ratio; None for a non-positive factor
    ar = a - ap
    kr = kp = 1.0
    for _ in range(_FIT_ITERS):
        keep = y * y < FIT_CLIP**2 * (kr * ar + kp * ap)
        if keep.sum() < MODEL_VAR_MIN_OBS:
            return None
        w = 1.0 / a[keep] ** 2
        y2, r, p = y[keep] ** 2, ar[keep], ap[keep]
        m = np.array(
            [
                [np.sum(w * r * r), np.sum(w * r * p)],
                [np.sum(w * r * p), np.sum(w * p * p)],
            ]
        )
        try:
            k = np.linalg.solve(m, np.array([np.sum(w * y2 * r), np.sum(w * y2 * p)]))
        except np.linalg.LinAlgError:
            return None
        if not (np.all(np.isfinite(k)) and np.all(k > 0)):
            return None
        done = abs(k[1] - kp) < 1e-6 * kp
        kr, kp = float(k[0]), float(k[1])
        if done:
            break
    return kp


def _robust_var(z) -> Optional[float]:
    return _robust_sd(z) ** 2 if z.size >= 2 else None


def _score(im, bg, var, gain) -> dict:
    # deviance residuals of y under FAMILY with variance var (Gaussian where bg <= 0)
    lam = bg / gain
    n = (im + bg) / gain
    vph = var / gain**2
    pos = lam > 0
    nn = np.clip(n, 1e-12, None)
    dev = np.where(
        pos,
        2.0
        * (np.where(n > 0, nn * np.log(nn / np.where(pos, lam, 1.0)), 0.0) - (n - lam)),
        0.0,
    )
    r = np.where(
        pos,
        np.sign(n - lam)
        * np.sqrt(np.clip(dev, 0.0, None) * np.where(pos, lam, 1.0) / vph),
        (n - lam) / np.sqrt(vph),
    )
    out = {"n": int(r.size), "robust_var": _robust_var(r)}
    for p in _TAILS:
        t = NormalDist().inv_cdf(1.0 - p)
        out[f"low_{p:g}"] = float(np.mean(r < -t) / p) if r.size else None
        out[f"high_{p:g}"] = float(np.mean(r > t) / p) if r.size else None
    return out


def _boxes(conn) -> Optional[dict]:
    # the spot-free boxes with a model variance, as float32 / int64 arrays
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if "null_boxes" not in tables:
        return None
    rows = conn.execute("""
        SELECT excess AS y, model_var AS a, model_var_photon AS ap, n_pixels AS n_pix,
               coalesce(n_masked, 0) AS n_masked
        FROM null_boxes WHERE model_var > 0 AND excess IS NOT NULL AND n_pixels > 0
        """).fetchnumpy()
    out = {k: np.asarray(rows[k], dtype=np.float32) for k in ("y", "a", "ap")}
    out["ap"] = np.clip(np.nan_to_num(out["ap"], nan=0.0), 0.0, out["a"])
    out.update({k: np.asarray(rows[k]).astype(np.int64) for k in ("n_pix", "n_masked")})
    return out


def _empirical(boxes: Optional[dict]) -> dict:
    # ratio_a, ratio_b (None where the boxes cannot give it), boxes, photon share
    out = {"ratio_a": None, "ratio_b": None, "n_boxes": 0, "photon_share": None}
    if boxes is None:
        return out
    whole = boxes["n_masked"] == 0
    y, a, ap = boxes["y"][whole], boxes["a"][whole], boxes["ap"][whole]
    out["n_boxes"] = int(whole.sum())
    if y.size < MODEL_VAR_MIN_OBS:
        return out
    q05, q50, q95 = (float(v) for v in np.quantile(ap / a, [0.05, 0.5, 0.95]))
    out["photon_share"] = {"q05": q05, "q50": q50, "q95": q95}
    out["ratio_a"] = _fit_ratio(y, a)
    if q95 - q05 >= SHARE_SPREAD:
        out["ratio_b"] = _fit_photon_ratio(y, a, ap)
    elif q05 >= PHOTON_DOMINATED:
        out["ratio_b"] = out["ratio_a"]
    return out


def _choose(term: str, ratio: Optional[float], tolerance: float) -> tuple[float, str]:
    # the factor on the model's term and where the term comes from
    if ratio is None:
        return 1.0, "model_unchecked"
    if abs(math.log(ratio)) <= math.log1p(tolerance):
        return 1.0, "model"
    warnings.warn(
        f"error model: the spot-free boxes give {ratio:.3f} times the noise model's {term} "
        f"(tolerance {tolerance:.0%}); {term} takes the empirical value",
        RuntimeWarning,
        stacklevel=3,
    )
    return float(ratio), "empirical"


def calibrate_error_model(
    conn,
    *,
    signal_gain: Optional[float] = None,
    alpha: Optional[float] = MODEL_VAR_ALPHA,
    offset: float = REF_OFFSET,
    tolerance: float = TOLERANCE,
    seed: int = MODEL_VAR_SEED,
) -> Optional[dict]:
    """Write ``err_a``, ``err_b`` and the ``error_model`` table.

    Parameters
    ----------
    conn : duckdb.DuckDBPyConnection
        Writable connection to a probixi database.
    signal_gain : float, optional
        ADU per signal photon, the model's ``B``. None takes
        ``integration.adu_per_photon``.
    alpha : float or None, default 1e-3
        Largest ``enrich_p`` of a lattice whose reflections past its limit enter
        the check; None, or too few of them under it, uses every lattice.
    offset : float, default :data:`REF_OFFSET`
        A reflection of the check lies this far (nm^-1) past its crystal's limit.
    tolerance : float, default :data:`TOLERANCE`
        Largest relative disagreement at which a term keeps the model's value.
    seed : int, default 1988
        Seed of the reflections drawn for the check.

    Returns
    -------
    dict or None
        The ``error_model`` row, or None for a database without a signal gain or
        without ``reflections.model_var`` (the columns are then left as they were).
    """
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if not {"integration", "reflections", "crystals"} <= tables:
        return None
    if "model_var" not in {
        r[0] for r in conn.execute("DESCRIBE reflections").fetchall()
    }:
        return None
    if not conn.execute(
        "SELECT count(*) FROM reflections WHERE model_var > 0"
    ).fetchone()[0]:
        return None
    row = conn.execute("SELECT adu_per_photon FROM integration LIMIT 1").fetchone()
    gain = float(signal_gain) if signal_gain else float((row[0] if row else 0.0) or 0.0)
    if not gain > 0:
        return None

    boxes = _boxes(conn)
    emp = _empirical(boxes)
    factor_a, source_a = _choose("A", emp["ratio_a"], tolerance)
    factor_b, source_b = _choose("B", emp["ratio_b"], tolerance)
    err_b = factor_b * gain

    for col in ("err_a", "err_b"):
        conn.execute(f"ALTER TABLE reflections ADD COLUMN IF NOT EXISTS {col} DOUBLE")
    conn.execute(
        "UPDATE reflections SET err_a = CASE WHEN model_var > 0 THEN model_var * ? END, "
        "err_b = CASE WHEN n_pixels > 0 THEN ? END",
        [factor_a, err_b],
    )

    record = {
        "family": FAMILY,
        "y": "intensity + n_pixels * background - background_model (ADU)",
        "a_source": source_a,
        "b_source": source_b,
        "signal_gain": gain,
        "signal_gain_source": (
            "argument" if signal_gain else "integration.adu_per_photon"
        ),
        "err_b": err_b,
        "ratio_a": emp["ratio_a"],
        "ratio_b": emp["ratio_b"],
        "tolerance": float(tolerance),
        "n_boxes": emp["n_boxes"],
        "photon_share": json.dumps(emp["photon_share"]),
        "alpha": None if alpha is None else float(alpha),
        "offset_nm_inv": float(offset),
        "scatter": json.dumps(
            _scatter(conn, boxes, factor_a, err_b, alpha, offset, seed)
        ),
        "probixi_version": _probixi_version(),
    }
    conn.execute(
        "DROP TABLE IF EXISTS error_model_cells"
    )  # written by earlier versions
    conn.execute(_ERROR_MODEL_SCHEMA)
    conn.execute(
        f"INSERT INTO error_model ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
        list(record.values()),
    )
    return record


def _scatter(conn, boxes, factor_a, err_b, alpha, offset, seed) -> dict:
    # robust variance of y / sqrt(err_a) on the boxes, deviance residuals past the limit
    out = {}
    if boxes is not None and boxes["y"].size:
        z = boxes["y"] / np.sqrt(factor_a * boxes["a"])
        whole = boxes["n_masked"] == 0
        groups = {"whole": whole, "masked": ~whole}
        sizes, counts = np.unique(boxes["n_pix"][whole], return_counts=True)
        for n in sizes[counts >= MODEL_VAR_MIN_OBS]:
            groups[f"disk_{int(n)}"] = whole & (boxes["n_pix"] == n)
        out["boxes"] = {
            g: {"n": int(m.sum()), "robust_var": _robust_var(z[m])}
            for g, m in groups.items()
            if m.any()
        }
    ref = None
    for a in (alpha, None) if alpha is not None else (None,):
        gate, params = ("", []) if a is None else ("AND c.enrich_p <= ?", [float(a)])
        ref = conn.execute(
            f"""
            SELECT r.intensity + r.n_pixels * r.background - r.background_model AS im,
                   r.background_model AS bg, r.err_a AS v
            FROM reflections r JOIN crystals c USING (crystal_id)
            WHERE c.diffraction_limit_nm_inv > 0
              AND r.resolution_nm_inv > c.diffraction_limit_nm_inv + ? {gate}
              AND r.n_pixels > 0 AND r.background_model IS NOT NULL AND r.err_a > 0
              AND coalesce(r.n_masked, 0) = 0 AND coalesce(r.n_overlap, 0) = 0
            USING SAMPLE reservoir({MODEL_VAR_SAMPLE} ROWS) REPEATABLE ({int(seed)})
            """,
            [float(offset), *params],
        ).fetchnumpy()
        if ref["im"].size >= MODEL_VAR_MIN_OBS:
            break
    if ref is not None and ref["im"].size:
        im, bg, v = (np.asarray(ref[k], dtype=np.float32) for k in ("im", "bg", "v"))
        out["past_limit"] = _score(im, bg, v, err_b)
    return out


_ERROR_MODEL_SCHEMA = """
CREATE OR REPLACE TABLE error_model (
    family             VARCHAR,
    y                  VARCHAR,
    a_source           VARCHAR,
    b_source           VARCHAR,
    signal_gain        DOUBLE,
    signal_gain_source VARCHAR,
    err_b              DOUBLE,
    ratio_a            DOUBLE,
    ratio_b            DOUBLE,
    tolerance          DOUBLE,
    n_boxes            BIGINT,
    photon_share       VARCHAR,
    alpha              DOUBLE,
    offset_nm_inv      DOUBLE,
    scatter            VARCHAR,
    probixi_version    VARCHAR
)
"""

"""Per-reflection error model of a probixi database.

For ``y = intensity + n_pixels * background - background_model``, the disk sum less
the model background (ADU), and ``S`` the signal in the disk (ADU)::

    Var(y | S) = err_a + err_b S

Each term has two estimates.

- The noise model's. ``A`` is ``reflections.model_var``, the model's variance of
  ``y`` at zero signal (the disk's pixels and the local term of their model
  background, with the neighbour correlations). ``B`` is the signal gain,
  ``integration.adu_per_photon`` (ADU per signal photon).
- The empirical one, from the run's spot-free boxes (``null_boxes``: the same
  integration where no reflection lies). The scatter of their ``excess`` over
  ``model_var`` is the ratio of the empirical ``A`` to the model's
  (``ratio_a``). The photon part of that scatter, the slope of the boxes'
  variance against their photon level, is the ratio of the empirical ``B`` to
  the model's (``ratio_b``); it exists only where the boxes identify it
  (:data:`SHARE_SPREAD`, :data:`PHOTON_DOMINATED`).

A term takes the model's value while the two agree within :data:`TOLERANCE`. Past
it the term takes the empirical value, the model's times the ratio, with a
warning: the noise model does not describe this run. A run with too few boxes
keeps the model's values unchecked.

A relative variance of the signal (a term in ``S^2``) is not recorded: it has
the form of the scale error, which the merging program fits. The distribution is
the deviance-scaled Poisson of TorchSX with that variance (:data:`FAMILY`).

``error_model`` records both estimates, the choice and, in ``scatter``, the scatter
under the chosen law of the boxes (whole, partly masked, by disk size) and of the
reflections past their crystal's limit.
"""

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
)

__all__ = ["FAMILY", "TOLERANCE", "calibrate_error_model"]

#: distribution of y given S that err_a, err_b parameterise
FAMILY = "poisson_deviance"
#: largest relative disagreement of the empirical and the model's term at which
#: the model's is kept
TOLERANCE = 0.10
#: the photon share of ``model_var`` must spread this much (5 to 95%) over the
#: boxes for their variance to give a read and a photon part
SHARE_SPREAD = 0.3
#: with at least this photon share in 95% of the boxes, their scatter is the
#: photon part's
PHOTON_DOMINATED = 0.9
#: boxes farther than this from 0, in sigma of the fit, are left out of it
FIT_CLIP = 5.0
#: margin (nm^-1) past a crystal's limit that keeps its signal out of the scatter check
REF_OFFSET = 1.0
_FIT_ITERS = 8
#: tail probabilities, each side, of the scatter check
_TAILS = (1e-3, 1e-5)


def _fit_ratio(y, a) -> Optional[float]:
    """The factor ``k`` of ``y^2 = k a``: weighted least squares (weights
    ``1 / a^2``) over the values within FIT_CLIP sigma of the fit."""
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
    """The photon factor ``k_p`` of ``y^2 = k_r (a - ap) + k_p ap``, fitted as
    :func:`_fit_ratio` fits its one factor; None when either factor comes out
    non-positive."""
    ar = a - ap
    kr = kp = 1.0
    for _ in range(_FIT_ITERS):
        keep = y * y < FIT_CLIP**2 * (kr * ar + kp * ap)
        if keep.sum() < MODEL_VAR_MIN_OBS:
            return None
        w = 1.0 / a[keep] ** 2
        y2, r, p = y[keep] ** 2, ar[keep], ap[keep]
        m = np.array([[np.sum(w * r * r), np.sum(w * r * p)], [np.sum(w * r * p), np.sum(w * p * p)]])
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
    if z.size < 2:
        return None
    s = 1.4826 * np.median(np.abs(z - np.median(z)))
    return float(s * s)


def _score(im, bg, var, gain) -> dict:
    # deviance residuals of y under FAMILY with variance var (Gaussian where bg <= 0)
    lam = bg / gain
    n = (im + bg) / gain
    vph = var / gain**2
    pos = lam > 0
    nn = np.clip(n, 1e-12, None)
    dev = np.where(
        pos,
        2.0 * (np.where(n > 0, nn * np.log(nn / np.where(pos, lam, 1.0)), 0.0) - (n - lam)),
        0.0,
    )
    r = np.where(
        pos,
        np.sign(n - lam) * np.sqrt(np.clip(dev, 0.0, None) * np.where(pos, lam, 1.0) / vph),
        (n - lam) / np.sqrt(vph),
    )
    out = {"n": int(r.size), "robust_var": _robust_var(r)}
    for p in _TAILS:
        t = NormalDist().inv_cdf(1.0 - p)
        out[f"low_{p:g}"] = float(np.mean(r < -t) / p) if r.size else None
        out[f"high_{p:g}"] = float(np.mean(r > t) / p) if r.size else None
    return out


def _boxes(conn) -> Optional[dict]:
    # the spot-free boxes with a model variance, as float64 / int64 arrays
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if "null_boxes" not in tables:
        return None
    rows = conn.execute(
        """
        SELECT excess AS y, model_var AS a, model_var_photon AS ap, n_pixels AS n_pix,
               coalesce(n_masked, 0) AS n_masked
        FROM null_boxes WHERE model_var > 0 AND excess IS NOT NULL AND n_pixels > 0
        """
    ).fetchnumpy()
    out = {k: np.asarray(rows[k], dtype=np.float64) for k in ("y", "a", "ap")}
    out["ap"] = np.clip(np.nan_to_num(out["ap"], nan=0.0), 0.0, out["a"])
    out.update({k: np.asarray(rows[k]).astype(np.int64) for k in ("n_pix", "n_masked")})
    return out


def _empirical(boxes: Optional[dict]) -> dict:
    """``ratio_a``, ``ratio_b`` (empirical over model; None where the boxes do not
    give it), the boxes fitted and the quantiles of their photon share."""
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

    Returns
    -------
    dict or None
        The ``error_model`` row, or None for a database without a signal gain or
        without ``reflections.model_var`` (the columns are then left as they were).
    """
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if not {"integration", "reflections", "crystals"} <= tables:
        return None
    if "model_var" not in {r[0] for r in conn.execute("DESCRIBE reflections").fetchall()}:
        return None
    if not conn.execute("SELECT count(*) FROM reflections WHERE model_var > 0").fetchone()[0]:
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
        "signal_gain_source": "argument" if signal_gain else "integration.adu_per_photon",
        "err_b": err_b,
        "ratio_a": emp["ratio_a"],
        "ratio_b": emp["ratio_b"],
        "tolerance": float(tolerance),
        "n_boxes": emp["n_boxes"],
        "photon_share": json.dumps(emp["photon_share"]),
        "alpha": None if alpha is None else float(alpha),
        "offset_nm_inv": float(offset),
        "scatter": json.dumps(_scatter(conn, boxes, factor_a, err_b, alpha, offset)),
        "probixi_version": _probixi_version(),
    }
    conn.execute("DROP TABLE IF EXISTS error_model_cells")  # written by earlier versions
    conn.execute(_ERROR_MODEL_SCHEMA)
    conn.execute(
        f"INSERT INTO error_model ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
        list(record.values()),
    )
    return record


def _scatter(conn, boxes, factor_a, err_b, alpha, offset) -> dict:
    """Scatter under the chosen law: the robust variance of ``y / sqrt(err_a)`` over
    the boxes (whole, partly masked, each disk size with enough of them), and the
    deviance residuals of the reflections past their crystal's limit."""
    out = {}
    if boxes is not None and boxes["y"].size:
        z = boxes["y"] / np.sqrt(factor_a * boxes["a"])
        whole = boxes["n_masked"] == 0
        groups = {"whole": whole, "masked": ~whole}
        sizes, counts = np.unique(boxes["n_pix"][whole], return_counts=True)
        for n in sizes[counts >= MODEL_VAR_MIN_OBS]:
            groups[f"disk_{int(n)}"] = whole & (boxes["n_pix"] == n)
        out["boxes"] = {g: {"n": int(m.sum()), "robust_var": _robust_var(z[m])} for g, m in groups.items() if m.any()}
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
            USING SAMPLE reservoir({MODEL_VAR_SAMPLE} ROWS) REPEATABLE ({MODEL_VAR_SEED})
            """,
            [float(offset), *params],
        ).fetchnumpy()
        if ref["im"].size >= MODEL_VAR_MIN_OBS:
            break
    if ref is not None and ref["im"].size:
        im, bg, v = (np.asarray(ref[k], dtype=np.float64) for k in ("im", "bg", "v"))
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

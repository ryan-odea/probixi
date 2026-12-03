from __future__ import annotations

import json

import numpy as np
import pytest

duckdb = pytest.importorskip("duckdb")

# Two 100 x 100 panels side by side in x with a 2-pixel gap: a0's max_fs and
# a1's min_fs face each other (shared), every other edge is free.
_GEOM = """
clen = 0.1
res = 10000
photon_energy = 9000
a0/min_fs = 0
a0/max_fs = 99
a0/min_ss = 0
a0/max_ss = 99
a0/corner_x = -101
a0/corner_y = -50
a0/fs = +1.0x
a0/ss = +1.0y
a1/min_fs = 100
a1/max_fs = 199
a1/min_ss = 0
a1/max_ss = 99
a1/corner_x = 1
a1/corner_y = -50
a1/fs = +1.0x
a1/ss = +1.0y
"""


def test_parse_geometry_matches_read_geometry(tmp_path):
    from probixi.io.geometry import parse_geometry, read_geometry

    path = tmp_path / "two.geom"
    path.write_text(_GEOM)
    a, b = read_geometry(path), parse_geometry(_GEOM)
    assert a.panels == b.panels
    assert a.beam_center == b.beam_center and a.pixel_size == b.pixel_size


def _db(
    path,
    *,
    n=60_000,
    n_bg=280.0,
    gain=2.0,
    edge_factor=2.0,
    interior=1.1,
    seed=0,
    geometry=True,
):
    """Background-only reflections past their crystal's limit on the two panels.

    ``y`` scatters ``interior`` times the disk's summed per-pixel variance, and
    ``edge_factor`` times that within 3-5 px of a free ss edge (min_ss or max_ss).
    The rows spread over 40 frames, which the held-out check splits in two.
    """
    from probixi.io.db import _SCHEMA

    rng = np.random.default_rng(seed)
    panel = np.where(rng.random(n) < 0.5, "a0", "a1").astype(object)
    # fs at least 10 px from either fs edge; a third of the rows 3-5 px from a
    # free ss edge (min_ss or max_ss), the rest at least 10 px from both
    fs = rng.uniform(10.0, 89.0, n) + np.where(panel == "a1", 100.0, 0.0)
    near = rng.random(n) < 1 / 3
    d = rng.uniform(3.0, 5.0, n)
    ss = np.where(
        near, np.where(rng.random(n) < 0.5, d, 99.0 - d), rng.uniform(10.0, 89.0, n)
    )
    npix = rng.choice([21, 37], n)
    bmv = rng.uniform(2e3, 6e3, n)  # the annulus estimate's variance, ADU^2
    v0 = bmv * n_bg / npix
    f = interior * np.where(near, edge_factor, 1.0)
    bm = v0 / gain  # model background near its Poisson level, ADU
    im = rng.normal(0.0, np.sqrt(f * v0))
    bg = 5.0
    rows = dict(
        crystal_id=np.full(n, "c0", dtype=object),
        frame_id=np.array([f"f{i % 40}" for i in range(n)], dtype=object),
        intensity=im - npix * bg + bm,
        sigma=np.ones(n),
        background=np.full(n, bg),
        resolution_nm_inv=np.full(n, 4.5),
        panel=panel,
        fs=fs,
        ss=ss,
        n_pixels=npix,
        background_model=bm,
        background_model_var=bmv,
        n_masked=np.zeros(n, dtype=np.int64),
        n_overlap=np.zeros(n, dtype=np.int64),
    )
    conn = duckdb.connect(str(path))
    conn.execute(_SCHEMA)
    conn.execute(
        "INSERT INTO integration (r_peak, r_gap, r_bg, adu_per_photon, bg_annulus_pixels, aperture) "
        "VALUES (1.5, 4.0, 7.4, ?, ?, 'snr')",
        [gain, n_bg],
    )
    conn.execute(
        "INSERT INTO panels VALUES ('a0', 0, 99, 0, 99), ('a1', 100, 199, 0, 99)"
    )
    conn.execute(
        "INSERT INTO geometry (geometry_file) VALUES (?)", [_GEOM if geometry else None]
    )
    conn.execute(
        "INSERT INTO crystals (crystal_id, frame_id, diffraction_limit_nm_inv, enrich_p) VALUES ('c0', 'f0', 3.0, 1e-6)"
    )
    conn.register("rows", rows)
    cols = ", ".join(rows)
    conn.execute(f"INSERT INTO reflections ({cols}) SELECT {cols} FROM rows")
    conn.unregister("rows")
    return conn, rows, v0, near


def test_edge_kinds_from_geometry(tmp_path):
    from probixi.io.errmodel import edge_kinds

    conn, *_ = _db(tmp_path / "run.duckdb", n=10)
    try:
        kinds = edge_kinds(conn)
        assert (
            kinds["a0", "max_fs"] == "shared_fs"
            and kinds["a1", "min_fs"] == "shared_fs"
        )
        assert kinds["a0", "min_fs"] == "free_fs" and kinds["a1", "max_fs"] == "free_fs"
        assert {kinds[p, s] for p in ("a0", "a1") for s in ("min_ss", "max_ss")} == {
            "free_ss"
        }
        assert edge_kinds(conn, gap=1)["a0", "max_fs"] == "free_fs"  # the gap is 2 px
    finally:
        conn.close()
    conn, *_ = _db(tmp_path / "bare.duckdb", n=10, geometry=False)
    try:
        assert set(edge_kinds(conn).values()) == {"edge_ss", "edge_fs"}
    finally:
        conn.close()


def test_calibrate_error_model_recovers_the_planted_factors(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn, rows, v0, near = _db(tmp_path / "run.duckdb")
    try:
        rec = calibrate_error_model(conn, signal_gain=1.8)
        assert rec is not None and rec["family"] == "poisson_deviance"
        cells = conn.execute(
            "SELECT term, n_pixels, edge_kind, d_lo, factor FROM error_model_cells"
        ).fetchall()
        disk = {n: k for t, n, _, _, k in cells if t == "disk"}
        edge = {(e, d): k for t, _, e, d, k in cells if t == "edge"}
        assert disk[21] == pytest.approx(1.1, rel=0.05) and disk[37] == pytest.approx(
            1.1, rel=0.05
        )
        assert edge["free_ss", 3.0] == pytest.approx(2.0, rel=0.08)
        assert set(edge) == {("free_ss", 3.0)}  # no other cell holds enough rows
        got = conn.execute(
            "SELECT err_a, err_b FROM reflections ORDER BY rowid"
        ).fetchnumpy()
        expect = (
            v0
            * np.array([disk[n] for n in rows["n_pixels"]])
            * np.where(near, edge["free_ss", 3.0], 1.0)
        )
        np.testing.assert_allclose(got["err_a"], expect, rtol=1e-6)
        assert set(got["err_b"]) == {np.float32(1.8)}
        assert "err_c" not in {
            r[0] for r in conn.execute("DESCRIBE reflections").fetchall()
        }
        # factors fitted on half the frames score the other half as calibrated;
        # one factor leaves the edge rows wide
        held = json.loads(rec["heldout"])
        assert held["cells"]["all"]["robust_var"] == pytest.approx(1.0, abs=0.05)
        assert held["cells"]["free_ss"]["robust_var"] == pytest.approx(1.0, abs=0.08)
        assert held["one_factor"]["free_ss"]["robust_var"] > 1.5
        # a second run refits the same columns
        calibrate_error_model(conn, signal_gain=1.8)
        again = conn.execute(
            "SELECT err_a FROM reflections ORDER BY rowid"
        ).fetchnumpy()["err_a"]
        np.testing.assert_array_equal(again, got["err_a"])
        assert conn.execute("SELECT count(*) FROM error_model").fetchone() == (1,)
    finally:
        conn.close()


def test_calibrate_error_model_defaults_to_the_recorded_gain(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn, *_ = _db(tmp_path / "run.duckdb", n=5_000, gain=3.0)
    try:
        rec = calibrate_error_model(conn)
        assert (
            rec["signal_gain"] == 3.0
            and rec["signal_gain_source"] == "integration.adu_per_photon"
        )
    finally:
        conn.close()


def test_calibrate_error_model_skips_without_reference(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn, *_ = _db(tmp_path / "run.duckdb", n=5_000)
    try:
        conn.execute(
            "UPDATE crystals SET diffraction_limit_nm_inv = 4.0"
        )  # nothing 1 nm^-1 past it
        assert calibrate_error_model(conn) is None
        cols = {r[0] for r in conn.execute("DESCRIBE reflections").fetchall()}
        assert "err_a" not in cols
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        assert not {"error_model", "error_model_cells"} & tables
    finally:
        conn.close()


def test_recalibrate_model_variance_refits_the_error_model(tmp_path):
    from probixi.io.db import recalibrate_model_variance
    from probixi.io.errmodel import calibrate_error_model

    conn, *_ = _db(tmp_path / "run.duckdb", n=20_000)
    try:
        calibrate_error_model(conn, signal_gain=1.8)
        before = conn.execute(
            "SELECT err_a FROM reflections ORDER BY rowid"
        ).fetchnumpy()["err_a"]
        conn.execute("UPDATE error_model_cells SET factor = 9.0")
        recalibrate_model_variance(conn)
        gain = conn.execute("SELECT signal_gain FROM error_model").fetchone()[0]
        assert gain == np.float32(1.8)
        after = conn.execute(
            "SELECT err_a FROM reflections ORDER BY rowid"
        ).fetchnumpy()["err_a"]
        np.testing.assert_allclose(after, before, rtol=1e-9)
    finally:
        conn.close()

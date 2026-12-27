from __future__ import annotations

import json
import warnings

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
    n_refl=4000,
    n_boxes=40_000,
    gain=2.0,
    n_bg=280.0,
    ratio=1.0,
    share=(0.95, 0.99),
    k_read=None,
    k_photon=None,
    masked=0.0,
    seed=0,
):
    """Signal-free reflections past their crystal's limit, and spot-free boxes.

    A box's ``excess`` scatters ``k_read`` times the read part and ``k_photon``
    times the photon part of its ``model_var`` (both ``ratio`` by default), with a
    photon share uniform in ``share``. A fraction ``masked`` of the boxes lost
    pixels to the mask and scatters half as much. The reflections scatter
    ``ratio`` times their ``model_var``.
    """
    from probixi.io.db import _SCHEMA

    rng = np.random.default_rng(seed)
    k_read = ratio if k_read is None else k_read
    k_photon = ratio if k_photon is None else k_photon
    npix = rng.choice([21, 37], n_refl)
    a = rng.uniform(2e3, 6e3, n_refl)
    bm = a / gain  # model background near its Poisson level, ADU
    y = rng.normal(0.0, np.sqrt(ratio * a))
    bg = 5.0
    rows = dict(
        crystal_id=np.full(n_refl, "c0", dtype=object),
        frame_id=np.array([f"f{i % 40}" for i in range(n_refl)], dtype=object),
        intensity=y - npix * bg + bm,
        sigma=np.ones(n_refl),
        background=np.full(n_refl, bg),
        resolution_nm_inv=np.full(n_refl, 4.5),
        panel=np.full(n_refl, "a0", dtype=object),
        fs=rng.uniform(10.0, 89.0, n_refl),
        ss=rng.uniform(10.0, 89.0, n_refl),
        n_pixels=npix,
        background_model=bm,
        background_model_var=a * npix / n_bg,
        model_var=a,
        model_var_photon=0.97 * a,
        n_masked=np.zeros(n_refl, dtype=np.int64),
        n_overlap=np.zeros(n_refl, dtype=np.int64),
    )
    ab = rng.uniform(2e3, 6e3, n_boxes)
    apb = ab * rng.uniform(*share, n_boxes)
    lost = rng.random(n_boxes) < masked
    v = (k_read * (ab - apb) + k_photon * apb) * np.where(lost, 0.5, 1.0)
    boxes = dict(
        frame_id=np.array([f"f{i % 40}" for i in range(n_boxes)], dtype=object),
        fs=rng.uniform(10.0, 89.0, n_boxes),
        ss=rng.uniform(10.0, 89.0, n_boxes),
        panel=np.full(n_boxes, "a0", dtype=object),
        n_pixels=np.where(lost, 16, 21),
        n_masked=np.where(lost, 5, 0),
        background_model=ab / gain,
        excess=rng.normal(0.0, np.sqrt(v)),
        model_var=ab,
        model_var_photon=apb,
    )
    conn = duckdb.connect(str(path))
    conn.execute(_SCHEMA)
    conn.execute(
        "INSERT INTO integration (r_peak, r_gap, r_bg, adu_per_photon, bg_annulus_pixels, aperture) "
        "VALUES (1.5, 4.0, 7.4, ?, ?, 'snr')",
        [gain, n_bg],
    )
    conn.execute("INSERT INTO panels VALUES ('a0', 0, 99, 0, 99)")
    conn.execute(
        "INSERT INTO crystals (crystal_id, frame_id, diffraction_limit_nm_inv, enrich_p) VALUES ('c0', 'f0', 3.0, 1e-6)"
    )
    for table, data in (("reflections", rows), ("null_boxes", boxes)):
        conn.register("data", data)
        cols = ", ".join(data)
        conn.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM data")
        conn.unregister("data")
    return conn


def _law(conn):
    return conn.execute(
        "SELECT model_var, err_a, err_b FROM reflections ORDER BY rowid"
    ).fetchnumpy()


def test_error_model_keeps_the_noise_model_while_the_boxes_agree(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", ratio=1.04)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rec = calibrate_error_model(conn)
        assert rec["family"] == "poisson_deviance"
        assert (rec["a_source"], rec["b_source"]) == ("model", "model")
        assert rec["ratio_a"] == pytest.approx(1.04, rel=0.02)
        assert (
            rec["ratio_b"] == rec["ratio_a"]
        )  # photon-dominated boxes: their scatter is the photon part's
        assert (
            rec["signal_gain"] == 2.0
            and rec["signal_gain_source"] == "integration.adu_per_photon"
        )
        assert rec["err_b"] == 2.0 and rec["n_boxes"] == 40_000
        got = _law(conn)
        np.testing.assert_array_equal(got["err_a"], got["model_var"])
        assert set(got["err_b"]) == {2.0}
        scatter = json.loads(rec["scatter"])
        assert scatter["boxes"]["whole"]["robust_var"] == pytest.approx(1.04, abs=0.05)
        assert set(scatter["boxes"]) == {"whole", "disk_21"}
        assert scatter["past_limit"]["robust_var"] == pytest.approx(1.04, abs=0.1)
        # a second run writes the same columns and one record
        conn.execute(
            "CREATE TABLE error_model_cells (term VARCHAR)"
        )  # of an earlier version
        calibrate_error_model(conn)
        np.testing.assert_array_equal(_law(conn)["err_a"], got["err_a"])
        assert conn.execute("SELECT count(*) FROM error_model").fetchone() == (1,)
        assert "error_model_cells" not in {
            r[0] for r in conn.execute("SHOW TABLES").fetchall()
        }
    finally:
        conn.close()


def test_error_model_goes_empirical_with_a_warning_when_the_boxes_disagree(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", ratio=1.3)
    try:
        with pytest.warns(RuntimeWarning, match="noise model's A") as caught:
            rec = calibrate_error_model(conn)
        assert any("noise model's B" in str(w.message) for w in caught)
        assert (rec["a_source"], rec["b_source"]) == ("empirical", "empirical")
        assert rec["ratio_a"] == pytest.approx(1.3, rel=0.02)
        got = _law(conn)
        np.testing.assert_allclose(
            got["err_a"], rec["ratio_a"] * got["model_var"], rtol=1e-12
        )
        assert rec["err_b"] == pytest.approx(2.0 * rec["ratio_a"], rel=1e-12) and set(
            got["err_b"]
        ) == {rec["err_b"]}
        scatter = json.loads(rec["scatter"])
        assert scatter["boxes"]["whole"]["robust_var"] == pytest.approx(1.0, abs=0.05)
        assert scatter["past_limit"]["robust_var"] == pytest.approx(1.0, abs=0.1)
        # a wider tolerance keeps the model
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rec = calibrate_error_model(conn, tolerance=0.5)
        assert (rec["a_source"], rec["b_source"]) == ("model", "model") and rec[
            "tolerance"
        ] == 0.5
    finally:
        conn.close()


@pytest.mark.parametrize(
    "k_read, k_photon, b_source", [(1.0, 1.4, "empirical"), (1.6, 1.0, "model")]
)
def test_error_model_takes_B_from_the_photon_part_of_the_boxes(
    tmp_path, k_read, k_photon, b_source
):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(
        tmp_path / "run.duckdb", share=(0.2, 0.9), k_read=k_read, k_photon=k_photon
    )
    try:
        with pytest.warns(RuntimeWarning):
            rec = calibrate_error_model(conn)
        assert rec["ratio_b"] == pytest.approx(k_photon, rel=0.05)
        assert rec["b_source"] == b_source
        assert rec["err_b"] == pytest.approx(
            2.0 * (rec["ratio_b"] if b_source == "empirical" else 1.0), rel=1e-12
        )
        assert (
            rec["a_source"] == "empirical"
        )  # the boxes' scatter as a whole is off either way
        share = json.loads(rec["photon_share"])
        assert 0.2 < share["q05"] < share["q95"] < 0.9
    finally:
        conn.close()


def test_error_model_leaves_B_unchecked_where_the_boxes_do_not_identify_it(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", share=(0.45, 0.55), ratio=1.3)
    try:
        with pytest.warns(RuntimeWarning, match="noise model's A"):
            rec = calibrate_error_model(conn)
        assert (
            rec["ratio_b"] is None
            and rec["b_source"] == "model_unchecked"
            and rec["err_b"] == 2.0
        )
        assert rec["a_source"] == "empirical"
    finally:
        conn.close()


def test_error_model_keeps_the_noise_model_unchecked_with_too_few_boxes(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", n_boxes=200, ratio=1.5)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rec = calibrate_error_model(conn)
        assert (rec["a_source"], rec["b_source"]) == (
            "model_unchecked",
            "model_unchecked",
        )
        assert (
            rec["ratio_a"] is None and rec["ratio_b"] is None and rec["n_boxes"] == 200
        )
        got = _law(conn)
        np.testing.assert_array_equal(got["err_a"], got["model_var"])
    finally:
        conn.close()


def test_error_model_fits_whole_boxes_and_reports_the_masked_ones(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", masked=0.3)
    try:
        rec = calibrate_error_model(conn)
        assert (
            rec["ratio_a"] == pytest.approx(1.0, rel=0.02)
            and rec["n_boxes"] < 40_000 * 0.75
        )
        scatter = json.loads(rec["scatter"])["boxes"]
        assert scatter["masked"]["robust_var"] == pytest.approx(0.5, abs=0.05)
        assert scatter["whole"]["robust_var"] == pytest.approx(1.0, abs=0.05)
    finally:
        conn.close()


def test_error_model_takes_the_signal_gain_given(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", gain=3.0)
    try:
        rec = calibrate_error_model(conn, signal_gain=1.8)
        assert (
            rec["signal_gain"] == 1.8
            and rec["signal_gain_source"] == "argument"
            and rec["err_b"] == 1.8
        )
    finally:
        conn.close()


def test_error_model_skips_a_database_without_model_variance(tmp_path):
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb", n_refl=100, n_boxes=100)
    try:
        conn.execute("UPDATE reflections SET model_var = NULL")
        assert calibrate_error_model(conn) is None
        assert "err_a" not in {
            r[0] for r in conn.execute("DESCRIBE reflections").fetchall()
        }
        assert "error_model" not in {
            r[0] for r in conn.execute("SHOW TABLES").fetchall()
        }
    finally:
        conn.close()


def test_recalibrate_model_variance_refits_the_error_model(tmp_path):
    from probixi.io.db import recalibrate_model_variance
    from probixi.io.errmodel import calibrate_error_model

    conn = _db(tmp_path / "run.duckdb")
    try:
        calibrate_error_model(conn, signal_gain=1.8)
        before = _law(conn)["err_a"]
        conn.execute("UPDATE reflections SET err_a = 0.0")
        recalibrate_model_variance(conn)
        assert conn.execute("SELECT signal_gain FROM error_model").fetchone() == (1.8,)
        np.testing.assert_allclose(_law(conn)["err_a"], before, rtol=1e-12)
    finally:
        conn.close()

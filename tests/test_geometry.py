from __future__ import annotations

import pytest

from probixi.io import Geometry, read_geometry
from probixi.io.geometry import EV_ANGSTROM, _parse_mask_bits


def test_reads_real_eiger_geometry(geometry):
    assert geometry.distance == pytest.approx(0.2007)
    assert geometry.parameters["max_adu"] == pytest.approx(12287.0)
    assert len(geometry.panels) == 1
    assert "0" in geometry.panels


def test_pixel_size_from_res(geometry):
    # pixel size = 1 / res metres
    assert geometry.pixel_size == pytest.approx(1.0 / 13333.3)


def test_wavelength_from_photon_energy(geometry):
    assert geometry.wavelength == pytest.approx(EV_ANGSTROM / 12398.0)


def test_beam_center_from_single_panel(geometry):
    # beam_center = (-corner_y - 0.5, -corner_x - 0.5) for a single panel
    row, col = geometry.beam_center
    assert row == pytest.approx(1079.959892)
    assert col == pytest.approx(1019.901102)


def test_bad_regions_parsed(geometry):
    by_name = {br.name: br for br in geometry.bad_regions}
    assert set(by_name) == {"bad_shadow", "bad_shadow_2"}
    shadow = by_name["bad_shadow"]
    assert (shadow.min_ss, shadow.max_ss) == (1032, 1128)
    assert (shadow.min_fs, shadow.max_fs) == (0, 1075)


def test_scalar_coercion_keeps_strings(geometry):
    # numerics coerce to int/float; the dataset path stays a string
    assert isinstance(geometry.parameters["clen"], float)
    assert geometry.parameters["data"] == "/entry/data/data"


def test_to_dict_exposes_required_fields(geometry):
    d = geometry.to_dict()
    assert set(d) == {
        "beam_center",
        "clen",
        "pixel_size",
        "wavelength",
        "panels",
        "adu_per_photon",
    }
    assert d["clen"] == pytest.approx(0.2007)


def test_to_dict_reports_missing_fields():
    geom = Geometry(parameters={}, panels={})
    with pytest.raises(ValueError, match="missing required fields"):
        geom.to_dict()


def test_clen_given_as_hdf5_path_is_not_a_distance(tmp_path):
    path = tmp_path / "p.geom"
    path.write_text(
        "clen = /entry/instrument/detector/distance\n"
        "res = 13333.3\nwavelength = 1.0\n"
        "0/min_fs = 0\n0/max_fs = 9\n0/min_ss = 0\n0/max_ss = 9\n"
        "0/corner_x = -5\n0/corner_y = -5\n"
    )
    geom = read_geometry(path)
    assert geom.distance is None


def test_multi_panel_beam_center_is_shared_data_space_center(tmp_path):
    # Both panels put the beam at (min_ss - corner_y - 0.5, min_fs - corner_x - 0.5)
    path = tmp_path / "p.geom"
    path.write_text(
        "res = 13333.3\nwavelength = 1.0\nclen = 0.1\n"
        # p0 spans fs 0..9
        "p0/min_fs = 0\np0/max_fs = 9\np0/min_ss = 0\np0/max_ss = 9\n"
        "p0/corner_x = -15\np0/corner_y = -5\n"
        # p1 spans fs 10..19, same beam
        "p1/min_fs = 10\np1/max_fs = 19\np1/min_ss = 0\np1/max_ss = 9\n"
        "p1/corner_x = -5\np1/corner_y = -5\n"
    )
    geom = read_geometry(path)
    assert len(geom.panels) == 2
    row, col = geom.beam_center
    assert row == pytest.approx(4.5)
    assert col == pytest.approx(14.5)
    # a multi-panel geometry builds the indexer dict
    assert geom.to_dict()["beam_center"] == (pytest.approx(4.5), pytest.approx(14.5))


def test_data_layout_parsed_from_eiger(geometry):
    layout = geometry.data_layout
    assert layout is not None
    assert layout.data_path == "/entry/data/data"
    assert layout.dims == ["%", "ss", "fs"]
    assert (layout.event_axis, layout.ss_axis, layout.fs_axis) == (0, 1, 2)
    assert layout.fixed == {}


def test_mask_spec_parsed_from_eiger(geometry):
    spec = geometry.mask_spec
    assert spec is not None
    assert spec.mask_path == "/pixel_mask"
    assert spec.mask_file.endswith("mask.h5")
    assert spec.mask_good == 0x0
    assert spec.mask_bad == 0xFFFFFFFF


def test_parse_mask_bits_handles_hex_and_int():
    assert _parse_mask_bits("0xFFFFFFFF") == 0xFFFFFFFF
    assert _parse_mask_bits("0x0") == 0
    assert _parse_mask_bits(65535) == 65535
    assert _parse_mask_bits(None) == 0


def test_multipanel_layout_has_fixed_panel_selectors(multipanel_geom_file):
    geom = read_geometry(multipanel_geom_file)
    assert set(geom.panels) == {"0", "1"}
    # top-level layout omits the panel axis; each panel pins it via dim1
    assert geom.panel_layouts["0"].fixed == {1: 0}
    assert geom.panel_layouts["1"].fixed == {1: 1}
    assert geom.panel_layouts["0"].dims == ["%", 0, "ss", "fs"]
    assert geom.panel_layouts["1"].event_axis == 0
    # a multi-panel geometry builds the indexer dict
    assert geom.beam_center is not None
    assert geom.to_dict()["beam_center"] is not None


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        read_geometry("does-not-exist.geom")


def test_lab_frame_bad_region_parsed(tmp_path):
    # CrystFEL's other bad-region form: lab coordinates, not array indices.
    path = tmp_path / "lab.geom"
    path.write_text(
        "clen = 0.1\nphoton_energy = 12398.0\nres = 13333.3\n"
        "data = /entry/data/data\n"
        "badlab/min_x = -500\nbadlab/max_x = -50\n"
        "badlab/min_y = 460\nbadlab/max_y = 510\n"
        "0/min_fs = 0\n0/max_fs = 7\n0/min_ss = 0\n0/max_ss = 7\n"
        "0/corner_x = -4\n0/corner_y = -4\n"
        "0/fs = +1.0x +0.0y\n0/ss = +0.0x +1.0y\n",
        encoding="utf-8",
    )
    geom = read_geometry(path)
    (br,) = geom.bad_regions
    assert br.name == "badlab"
    assert br.is_lab_frame
    assert (br.min_x, br.max_x, br.min_y, br.max_y) == (-500.0, -50.0, 460.0, 510.0)
    assert br.min_fs is None


def test_unparseable_bad_region_warns(tmp_path):
    # A dropped region would leave its pixels unmasked without notice
    path = tmp_path / "partial.geom"
    path.write_text(
        "clen = 0.1\nphoton_energy = 12398.0\nres = 13333.3\n"
        "data = /entry/data/data\n"
        "badpartial/min_x = -500\nbadpartial/max_x = -50\n"
        "0/min_fs = 0\n0/max_fs = 7\n0/min_ss = 0\n0/max_ss = 7\n"
        "0/corner_x = -4\n0/corner_y = -4\n"
        "0/fs = +1.0x +0.0y\n0/ss = +0.0x +1.0y\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning, match="badpartial"):
        geom = read_geometry(path)
    assert geom.bad_regions == []


@pytest.mark.parametrize(
    "line, expected",
    [
        ("photon_energy = 12000.0 eV", EV_ANGSTROM / 12000.0),
        ("photon_energy = 12 keV", EV_ANGSTROM / 12000.0),
        ("wavelength = 1.2 A", 1.2),
        ("wavelength = 1.5e-10 m", 1.5),
    ],
)
def test_energy_keys_take_crystfel_units(tmp_path, line, expected):
    path = tmp_path / "u.geom"
    path.write_text(
        f"{line}\nres = 13333.3\nclen = 0.1\n"
        "0/min_fs = 0\n0/max_fs = 9\n0/min_ss = 0\n0/max_ss = 9\n"
        "0/corner_x = -5\n0/corner_y = -5\n"
    )
    assert read_geometry(path).wavelength == pytest.approx(expected)


_PANEL = (
    "{name}/min_fs = 0\n{name}/max_fs = 9\n"
    "{name}/min_ss = {ss}\n{name}/max_ss = {ss9}\n"
    "{name}/corner_x = -5\n{name}/corner_y = -5\n"
)


@pytest.mark.parametrize(
    "top, panel_res, expected",
    [
        ("", (13333.3, 13333.3), 1.0 / 13333.3),  # only the panels carry res
        ("res = 10000\n", (13333.3, 13333.3), 1.0 / 13333.3),  # panels override
        ("res = 10000\n", (None, None), 1.0 / 10000),
        ("res = 13333.3\n", (13333.3, None), 1.0 / 13333.3),
    ],
)
def test_pixel_size_reads_res_from_the_panels(tmp_path, top, panel_res, expected):
    body = f"photon_energy = 9000\nclen = 0.1\n{top}"
    for i, res in enumerate(panel_res):
        body += _PANEL.format(name=f"p{i}", ss=10 * i, ss9=10 * i + 9)
        if res is not None:
            body += f"p{i}/res = {res}\n"
    path = tmp_path / "res.geom"
    path.write_text(body)
    geom = read_geometry(path)
    assert geom.pixel_size == pytest.approx(expected)
    assert geom.to_dict()["pixel_size"] == pytest.approx(expected)


def test_panels_that_differ_in_res_stop_the_read(tmp_path):
    body = "photon_energy = 9000\nclen = 0.1\n"
    for i, res in enumerate((13333.3, 10000)):
        body += _PANEL.format(name=f"p{i}", ss=10 * i, ss9=10 * i + 9)
        body += f"p{i}/res = {res}\n"
    path = tmp_path / "mixed.geom"
    path.write_text(body)
    with pytest.raises(ValueError, match="differ in res"):
        read_geometry(path)
    # a top-level res does not hide one panel that overrides it
    path.write_text("res = 13333.3\n" + body.replace("p0/res = 13333.3\n", ""))
    with pytest.raises(ValueError, match="differ in res"):
        read_geometry(path)


def test_read_geometry_reads_the_mask0_names(tmp_path):
    body = (
        "photon_energy = 9000\nclen = 0.1\nres = 10000\n{mask}"
        "p0/min_fs = 0\np0/max_fs = 9\np0/min_ss = 0\np0/max_ss = 9\n"
        "p0/corner_x = 0\np0/corner_y = 0\np0/fs = x\np0/ss = y\n"
    )
    old = "mask = /m\nmask_file = m.h5\nmask_good = 0x0\nmask_bad = 0xFF\n"
    new = "mask0_data = /m\nmask0_file = m.h5\nmask0_goodbits = 0x0\nmask0_badbits = 0xFF\n"
    specs = []
    for i, mask in enumerate((old, new)):
        path = tmp_path / f"g{i}.geom"
        path.write_text(body.format(mask=mask))
        specs.append(read_geometry(path).mask_spec)
    assert specs[0] is not None
    assert specs[0] == specs[1]
    path = tmp_path / "two.geom"
    path.write_text(body.format(mask=new + "mask1_data = /n\n"))
    with pytest.warns(UserWarning, match="only mask0"):
        read_geometry(path)

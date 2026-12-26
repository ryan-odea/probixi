from __future__ import annotations

import copy
import hashlib
import math
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import duckdb
import numpy as np
import torch

from .._compat import SCHEMA_VERSION, torchsx_mismatch
from .._version import __version__
from ..indexer.lattice import B_to_cell
from .geometry import EV_ANGSTROM
from .writer import (
    A_INV_TO_NM_INV,
    _panel_bounds,
    _profile_radius,
    _reflection_flags,
    _StreamWriter,
)

if TYPE_CHECKING:
    from ..indexer.indexer import FrameIndexResult, IndexResult
    from .cell import CellParams

PathLike = Union[str, Path]
_DB_SUFFIXES = {".duckdb", ".db"}
_FLUSH_ROWS = 50_000


def is_duckdb_path(path: Optional[PathLike]) -> bool:
    """Whether ``path`` has a ``.duckdb`` or ``.db`` suffix."""
    return path is not None and Path(path).suffix.lower() in _DB_SUFFIXES


_FRAME_COLUMNS = (
    "frame_id",
    "frame_index",
    "filename",
    "event",
    "indexed",
    "n_peaks",
    "peak_resolution_nm_inv",
    "scale",
    "scale_sigma",
    "photon_energy_eV",
    "rank",
)
_CRYSTAL_COLUMNS = (
    "crystal_id",
    "frame_id",
    "lattice_index",
    "n_indexed",
    "rmsd",
    "mosaicity_deg",
    "profile_radius_nm_inv",
    "enrichment",
    "n_bright",
    "enrich_p",
    "diffraction_limit_nm_inv",
    "cell_a_A",
    "cell_b_A",
    "cell_c_A",
    "cell_alpha_deg",
    "cell_beta_deg",
    "cell_gamma_deg",
    "astar_x",
    "astar_y",
    "astar_z",
    "bstar_x",
    "bstar_y",
    "bstar_z",
    "cstar_x",
    "cstar_y",
    "cstar_z",
)

_REFLECTION_COLUMNS = (
    "crystal_id",
    "frame_id",
    "h",
    "k",
    "l",
    "intensity",
    "sigma",
    "peak",
    "background",
    "fs",
    "ss",
    "panel",
    "resolution_nm_inv",
    "n_pixels",
    "background_model",
    "background_model_var",
    "n_masked",
    "n_overlap",
    "model_var",
    "model_var_photon",
)

_NULL_BOX_COLUMNS = (
    "frame_id",
    "fs",
    "ss",
    "panel",
    "n_pixels",
    "n_masked",
    "background_model",
    "excess",
    "model_var",
    "model_var_photon",
)

_PANEL_COLUMNS = ("name", "min_fs", "max_fs", "min_ss", "max_ss")

_PEAK_COLUMNS = (
    "frame_id",
    "fs",
    "ss",
    "intensity",
    "resolution_nm_inv",
    "panel",
    "n_masked",
)

#: largest enrich_p in the model-variance fit; --enrich-alpha default, TorchSX gate
MODEL_VAR_ALPHA = 1e-3

_SCHEMA = """
CREATE TABLE geometry (
    beam_center_row  DOUBLE,
    beam_center_col  DOUBLE,
    clen             DOUBLE,
    pixel_size       DOUBLE,
    wavelength       DOUBLE,
    photon_energy_eV DOUBLE,
    adu_per_photon   DOUBLE,
    n_panels         INTEGER,
    geometry_file    VARCHAR
);

CREATE TABLE panels (
    name   VARCHAR,
    min_fs INTEGER,
    max_fs INTEGER,
    min_ss INTEGER,
    max_ss INTEGER
);

CREATE TABLE cell (
    a_A          DOUBLE,
    b_A          DOUBLE,
    c_A          DOUBLE,
    alpha_deg    DOUBLE,
    beta_deg     DOUBLE,
    gamma_deg    DOUBLE,
    volume_A3    DOUBLE,
    lattice_type VARCHAR,
    centering    VARCHAR,
    unique_axis  VARCHAR
);

CREATE TABLE calibration (
    probixi_version        VARCHAR,
    schema_version         INTEGER,
    n_seed_frames          INTEGER,
    gain                   DOUBLE,
    read_var               DOUBLE,
    flux_variance          BOOLEAN,
    background_fluctuation DOUBLE,
    mf_threshold           DOUBLE,
    target_noise_peaks     DOUBLE,
    tail_ratio             DOUBLE,
    n_quiet_frames         INTEGER,
    kappa                  DOUBLE,
    prior_peak             DOUBLE,
    var_scale              DOUBLE,
    aperture               VARCHAR,
    clen                   DOUBLE,
    cell_a_A               DOUBLE,
    cell_b_A               DOUBLE,
    cell_c_A               DOUBLE,
    cell_alpha_deg         DOUBLE,
    cell_beta_deg          DOUBLE,
    cell_gamma_deg         DOUBLE,
    rank                   INTEGER
);

CREATE TABLE integration (
    r_peak            DOUBLE,
    r_gap             DOUBLE,
    r_bg              DOUBLE,
    adu_per_photon    DOUBLE,
    bg_annulus_pixels DOUBLE,
    aperture          VARCHAR,
    bg_model_var_scale DOUBLE,
    bg_model_var_dmin_A DOUBLE,
    bg_model_var_ref VARCHAR,
    bg_model_var_alpha DOUBLE,
    bg_model_var_n_ref BIGINT
);

CREATE TABLE frames (
    frame_id                 VARCHAR PRIMARY KEY,
    frame_index              BIGINT,
    filename                 VARCHAR,
    event                    BIGINT,
    indexed                  BOOLEAN,
    n_peaks                  INTEGER,
    peak_resolution_nm_inv   DOUBLE,
    scale                    DOUBLE,
    scale_sigma              DOUBLE,
    photon_energy_eV         DOUBLE,
    rank                     INTEGER
);

CREATE TABLE crystals (
    crystal_id               VARCHAR PRIMARY KEY,
    frame_id                 VARCHAR,
    lattice_index            INTEGER,
    n_indexed                INTEGER,
    rmsd                     DOUBLE,
    mosaicity_deg            DOUBLE,
    profile_radius_nm_inv    DOUBLE,
    enrichment               DOUBLE,
    n_bright                 INTEGER,
    enrich_p                 DOUBLE,
    diffraction_limit_nm_inv DOUBLE,
    cell_a_A                 DOUBLE,
    cell_b_A                 DOUBLE,
    cell_c_A                 DOUBLE,
    cell_alpha_deg           DOUBLE,
    cell_beta_deg            DOUBLE,
    cell_gamma_deg           DOUBLE,
    astar_x                  DOUBLE,
    astar_y                  DOUBLE,
    astar_z                  DOUBLE,
    bstar_x                  DOUBLE,
    bstar_y                  DOUBLE,
    bstar_z                  DOUBLE,
    cstar_x                  DOUBLE,
    cstar_y                  DOUBLE,
    cstar_z                  DOUBLE
);

CREATE TABLE reflections (
    crystal_id        VARCHAR,
    frame_id          VARCHAR,
    h                 INTEGER,
    k                 INTEGER,
    l                 INTEGER,
    intensity         DOUBLE,
    sigma             DOUBLE,
    peak              DOUBLE,
    background        DOUBLE,
    fs                DOUBLE,
    ss                DOUBLE,
    panel             VARCHAR,
    resolution_nm_inv DOUBLE,
    n_pixels          INTEGER,
    background_model  DOUBLE,
    background_model_var DOUBLE,
    n_masked          INTEGER,
    n_overlap         INTEGER,
    model_var         DOUBLE,
    model_var_photon  DOUBLE
);

CREATE TABLE null_boxes (
    frame_id          VARCHAR,
    fs                DOUBLE,
    ss                DOUBLE,
    panel             VARCHAR,
    n_pixels          INTEGER,
    n_masked          INTEGER,
    background_model  DOUBLE,
    excess            DOUBLE,
    model_var         DOUBLE,
    model_var_photon  DOUBLE
);

CREATE TABLE peaks (
    frame_id           VARCHAR,
    fs                 DOUBLE,
    ss                 DOUBLE,
    intensity          DOUBLE,
    resolution_nm_inv  DOUBLE,
    panel              VARCHAR,
    n_masked           INTEGER
);
"""

_INDEXES = """
CREATE INDEX idx_reflections_frame ON reflections(frame_id);
CREATE INDEX idx_reflections_crystal ON reflections(crystal_id);
CREATE INDEX idx_crystals_frame ON crystals(frame_id);
CREATE INDEX idx_peaks_frame ON peaks(frame_id);
CREATE INDEX idx_null_boxes_frame ON null_boxes(frame_id);
"""


def frame_id(filename: str, event: int) -> str:
    """Return the database key of one file-event.

    Parameters
    ----------
    filename : str
        Source file, as recorded in ``frames.filename``.
    event : int
        Event index within the file.

    Returns
    -------
    str
        First 16 hex digits of the SHA-1 of ``"{filename}//{event}"``.

    Notes
    -----
    The key depends only on its inputs, so a peaks-only pass, an indexed pass and
    multi-GPU shards give the same frame the same ``frame_id``.
    """
    digest = hashlib.sha1(f"{filename}//{event}".encode("utf-8"))
    return digest.hexdigest()[:16]


def check_unique_frames(files: Optional[dict]) -> None:
    # frames are keyed by file and event, so a list may name each event once
    spans = sorted(
        (
            str(getattr(info, "filename", key)),
            int(getattr(info, "event_start", 0)),
            int(getattr(info, "n_frames", 0)),
        )
        for key, info in (files or {}).items()
    )
    end: dict[str, int] = {}
    for name, first, n in spans:
        if first < end.get(name, 0):
            raise ValueError(
                f"{name} event {first} is listed more than once; a database holds "
                "each frame once, so remove the repeat or write a .stream"
            )
        end[name] = first + n


class DuckDBOffloader(_StreamWriter):
    """Write index results to a DuckDB database.

    Run metadata goes into the ``geometry``, ``panels``, ``cell`` and
    ``integration`` tables. Every file-event becomes a row of ``frames`` and every
    accepted lattice a row of ``crystals``. Searched ``peaks`` are keyed by
    :func:`frame_id`, and integrated ``reflections`` by ``frame_id`` and
    ``crystal_id``. The frames that never indexed are added, and the indexes built,
    when the context exits.

    Parameters
    ----------
    path : str or Path
        Destination ``.duckdb`` or ``.db`` file, replaced if it exists.
    geometry : dict
        Indexer geometry: ``beam_center``, ``clen``, ``pixel_size``,
        ``wavelength``, ``adu_per_photon`` and, when available, ``panels``.
    cell : CellParams, optional
        Target cell, written to the ``cell`` table.
    geometry_file : str or Path, optional
        Geometry file stored in ``geometry.geometry_file``, with ``clen`` moved by
        any camera-length fit.
    files : dict, optional
        Loader file map. It resolves frame indices to file and event, and lists
        the frames that never indexed, which get ``indexed = FALSE``. Without it,
        ``frames`` holds only the frames passed to :meth:`write`.
    frame_range : tuple of int, optional
        Half-open range ``[lo, hi)`` of global frame indices this writer owns.
        Only frames in it receive unindexed rows, as ``--start``/``--stop`` and
        multi-GPU blocks require. ``None`` covers every file-event.
    panel : str, default "0"
        Panel name for peaks and reflections outside every geometry panel.
    integration : dict, optional
        Integration recipe (``radii``, ``adu_per_photon``, ``bg_annulus_pixels``,
        ``aperture``), as :attr:`~probixi.Probixi.integration_recipe` returns it.
    calibration : dict or callable, optional
        Calibration provenance, as :attr:`~probixi.Probixi.calibration_summary`
        returns it, written to ``calibration`` on exit.
    rank : int, default 0
        Worker that processed these frames, stored in ``frames.rank`` and
        ``calibration.rank`` so each frame joins the calibration it used.
    calibrate_model_var : bool, default True
        Rescale ``background_model_var`` on exit with
        :func:`calibrate_model_variance`. Multi-GPU ranks leave this to
        :func:`~probixi.tools.multigpu.merge_dbs`.
    calibrate_alpha : float or None, default 1e-3
        Largest ``enrich_p`` of a lattice in that fit, independent of the
        enrichment gate on the written lattices. None uses every lattice.
    error_model : bool, default True
        After that, write each reflection's error model (``err_a``, ``err_b``)
        with :func:`~probixi.io.errmodel.calibrate_error_model`.

    Notes
    -----
    Use as a context manager, as for :class:`DataOffloader`, or through
    :meth:`~probixi.indexer.IndexStream.to_db`::

        with DuckDBOffloader(out, geometry=geom, cell=cell, files=files) as off:
            stream.to_stream(off)
    """

    def __init__(
        self,
        path: PathLike,
        geometry: dict,
        *,
        cell: Optional["CellParams"] = None,
        geometry_file: Optional[PathLike] = None,
        files: Optional[dict] = None,
        frame_range: Optional[tuple[int, int]] = None,
        panel: str = "0",
        integration: Optional[dict] = None,
        calibration=None,
        rank: int = 0,
        calibrate_model_var: bool = True,
        calibrate_alpha: Optional[float] = MODEL_VAR_ALPHA,
        error_model: bool = True,
    ):
        super().__init__(
            path,
            geometry,
            geometry_file=geometry_file,
            files=files,
            panel=panel,
        )
        check_unique_frames(files)
        self.cell = cell
        self.integration = integration
        self.calibration = calibration
        self.rank = int(rank)
        self.calibrate_model_var = bool(calibrate_model_var)
        self.calibrate_alpha = calibrate_alpha
        self.model_var_scale: Optional[float] = None
        self.error_model = bool(error_model)
        self.error_model_record: Optional[dict] = None
        self._crystal_rows: list[tuple] = []
        self._frame_range = frame_range
        self._conn = None
        self._frame_rows: list[tuple] = []
        self._refl_chunks: list[tuple] = []
        self._peak_chunks: list[tuple] = []
        self._null_chunks: list[tuple] = []
        self._n_refl = 0
        self._n_peak = 0
        self._seen: set[int] = set()
        self._recip_scale: dict[str, float] = {}  # lambda0 / frame lambda, by frame id
        self._inserter: Optional[ThreadPoolExecutor] = None
        self._inserting: Optional[Future] = None

    def __enter__(self) -> "DuckDBOffloader":
        # Rank 0 alone warns when the installed TorchSX cannot read this schema
        mismatch = torchsx_mismatch() if self.rank == 0 else None
        if mismatch:
            warnings.warn(mismatch, stacklevel=2)
        if self.path.exists():
            self.path.unlink()
        self._conn = duckdb.connect(str(self.path))
        self._conn.execute("BEGIN TRANSACTION")
        self._conn.execute(_SCHEMA)
        self._write_metadata_tables()
        self._conn.execute("COMMIT")
        self._inserter = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *exc) -> None:
        if self._conn is None:
            return
        try:
            self._drain()
            self._emit_unindexed()
            self._flush()
            self._write_calibration()
            if self.calibrate_model_var and exc[0] is None:
                self.model_var_scale = calibrate_model_variance(
                    self._conn, alpha=self.calibrate_alpha
                )
                if self.error_model:
                    from .errmodel import calibrate_error_model

                    self.error_model_record = calibrate_error_model(
                        self._conn, alpha=self.calibrate_alpha
                    )
            self._conn.execute(_INDEXES)
        finally:
            if self._inserter is not None:
                self._inserter.shutdown()
                self._inserter = None
            self._conn.close()
            self._conn = None

    def _write_calibration(self) -> None:
        assert self._conn is not None
        cal = self.calibration() if callable(self.calibration) else self.calibration
        if cal:
            cell = cal.get("cell") or (None,) * 6
            self._conn.execute(
                "INSERT INTO calibration VALUES (" + ", ".join("?" * 23) + ")",
                [
                    _probixi_version(),
                    SCHEMA_VERSION,
                    cal.get("n_seed_frames"),
                    *(_as_float(cal.get(k)) for k in ("gain", "read_var")),
                    (
                        None
                        if cal.get("flux_variance") is None
                        else bool(cal["flux_variance"])
                    ),
                    *(
                        _as_float(cal.get(k))
                        for k in (
                            "background_fluctuation",
                            "mf_threshold",
                            "target_noise_peaks",
                            "tail_ratio",
                        )
                    ),
                    cal.get("n_quiet_frames"),
                    *(
                        _as_float(cal.get(k))
                        for k in ("kappa", "prior_peak", "var_scale")
                    ),
                    cal.get("aperture"),
                    _as_float(cal.get("clen")),
                    *(_as_float(x) for x in cell),
                    self.rank,
                ],
            )

    def write(self, result: Union["IndexResult", "FrameIndexResult"]) -> None:
        """Buffer one frame and its lattices.

        Parameters
        ----------
        result : IndexResult or FrameIndexResult
            One lattice, or every lattice found on one frame.
        """
        if self._conn is None:
            raise RuntimeError("DuckDBOffloader must be used as a context manager")
        crystals = getattr(result, "crystals", [result])
        filename, event = self._locate(result.frame_index)
        fid = frame_id(filename, event)
        self._note_wavelength(fid, filename, event)
        peaks = self._peaks(result)
        total = 0
        refl_chunks, crystal_rows = [], []
        for lattice_index, crystal in enumerate(crystals):
            cid = f"{fid}:{lattice_index}"
            refl = self._reflections(crystal)
            total += refl[0].shape[1]
            refl_chunks.append((cid, fid, *refl))
            crystal_rows.append(self._crystal_row(crystal, cid, fid, lattice_index))
        frame = self._frame_row(
            fid,
            filename,
            event,
            result.frame_index,
            result.n_peaks,
            indexed=bool(crystals),
            scale=crystals[0].scale if crystals else None,
            scale_sigma=crystals[0].scale_sigma if crystals else None,
        )
        self._peak_chunks.append((fid, peaks))
        boxes = next(
            (c.null_boxes for c in crystals if getattr(c, "null_boxes", None)), None
        )
        if boxes is not None:
            self._null_chunks.append((fid, _null_box_host(boxes)))
        self._refl_chunks += refl_chunks
        self._crystal_rows += crystal_rows
        self._frame_rows.append(frame)
        self._n_peak += peaks.shape[1]
        self._n_refl += total
        if result.frame_index is not None:
            self._seen.add(int(result.frame_index))
        self._maybe_flush()

    def write_peaks(self, result) -> None:
        """Buffer one frame's peak search for a peaks-only run.

        The frame gets a ``frames`` row with ``indexed = FALSE`` and its peaks go to
        ``peaks``; ``crystals`` and ``reflections`` stay empty.

        Parameters
        ----------
        result : PeakResult
            One item of :meth:`~probixi.Probixi.peak_stream`.
        """
        if self._conn is None:
            raise RuntimeError("DuckDBOffloader must be used as a context manager")
        filename, event = self._locate(result.frame_index)
        fid = frame_id(filename, event)
        self._note_wavelength(fid, filename, event)

        stats = result.kept_stats
        peaks = _to_array(
            torch.stack([stats.row_centroid, stats.col_centroid, stats.intensity_sum])
        )
        peaks = np.vstack([peaks, _nan_array(stats.n_masked, peaks.shape[1])])
        frame = self._frame_row(
            fid, filename, event, result.frame_index, peaks.shape[1], indexed=False
        )
        self._peak_chunks.append((fid, peaks))
        self._n_peak += peaks.shape[1]
        self._frame_rows.append(frame)
        if result.frame_index is not None:
            self._seen.add(int(result.frame_index))
        self._maybe_flush()

    def _note_wavelength(self, fid: str, filename: str, event: int) -> None:
        wl = self._frame_geometry(filename, event)["wavelength"]
        if wl != self.geometry["wavelength"]:
            self._recip_scale[fid] = float(self.geometry["wavelength"]) / float(wl)

    def _recips(self, fid, n, row, col) -> np.ndarray:
        scale = np.repeat([self._recip_scale.get(f, 1.0) for f in fid], n)
        return np.array(self._resolution_nm_inv_many(zip(row, col))) * scale

    def _maybe_flush(self) -> None:
        if (
            self._n_refl >= _FLUSH_ROWS
            or self._n_peak >= _FLUSH_ROWS
            or len(self._frame_rows) >= _FLUSH_ROWS
        ):
            self._flush_behind()

    def _flush_behind(self) -> None:
        # Insert the buffered rows on the writer thread one flush at a time
        self._drain()
        if self._inserter is None:
            self._flush()
            return
        batch = copy.copy(self)
        self._frame_rows, self._crystal_rows = [], []
        self._refl_chunks, self._peak_chunks, self._null_chunks = [], [], []
        self._recip_scale = {}
        self._n_refl = self._n_peak = 0
        self._inserting = self._inserter.submit(batch._flush)

    def _drain(self) -> None:
        # Wait for the flush in flight and raise its error here
        if self._inserting is not None:
            inserting, self._inserting = self._inserting, None
            inserting.result()

    def _write_metadata_tables(self) -> None:
        assert self._conn is not None
        g = self.geometry
        bc = [
            None if v is None else float(v) + 0.5
            for v in g.get("beam_center") or (None, None)
        ]
        wavelength = g.get("wavelength")
        photon_eV = (
            EV_ANGSTROM / float(wavelength) if wavelength not in (None, 0.0) else None
        )
        geom_text = None
        if self._geometry_file and self._geometry_file.is_file():
            geom_text = self._geometry_text()
        panels = _panel_bounds(g.get("panels"))
        self._conn.execute(
            "INSERT INTO geometry VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                _as_float(bc[0]),
                _as_float(bc[1]),
                _as_float(g.get("clen")),
                _as_float(g.get("pixel_size")),
                _as_float(wavelength),
                photon_eV,
                _as_float(g.get("adu_per_photon")),
                len(panels),
                geom_text,
            ],
        )
        if panels:
            self._insert("panels", _columns(_PANEL_COLUMNS, panels))
        if self.integration:
            r = self.integration
            radii = r.get("radii") or (None, None, None)
            self._conn.execute(
                "INSERT INTO integration (r_peak, r_gap, r_bg, adu_per_photon, "
                "bg_annulus_pixels, aperture) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    *(_as_float(x) for x in radii),
                    _as_float(r.get("adu_per_photon")),
                    _as_float(r.get("bg_annulus_pixels")),
                    r.get("aperture"),
                ],
            )
        if self.cell is not None:
            c = self.cell
            self._conn.execute(
                "INSERT INTO cell VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    c.a,
                    c.b,
                    c.c,
                    math.degrees(c.alpha),
                    math.degrees(c.beta),
                    math.degrees(c.gamma),
                    c.volume,
                    c.lattice_type,
                    c.centering,
                    c.unique_axis,
                ],
            )

    def _peaks(self, result: "IndexResult") -> np.ndarray:
        return np.array(
            [
                *_to_array(result.positions).reshape(-1, 2).T,
                _to_array(result.intensities),
                _nan_array(result.peak_n_masked, len(result.intensities)),
            ]
        )

    def _reflections(self, result: "IndexResult") -> tuple:
        # pos (2, N), hkl (3, N), I/sigma/peak/bg (4, N), extras (5, N); NaN unrecorded
        if result.predicted_hkl is not None:
            assert (
                result.predicted_positions is not None
                and result.predicted_intensities is not None
                and result.predicted_sigmas is not None
                and result.predicted_peak is not None
                and result.predicted_background is not None
            )
            pos = _to_array(result.predicted_positions).T
            hkl = _to_array(result.predicted_hkl, dtype=np.int64).T
            vals = _to_array(
                torch.stack(
                    [
                        result.predicted_intensities,
                        result.predicted_sigmas,
                        result.predicted_peak,
                        result.predicted_background,
                    ]
                )
            )
            extras = _reflection_extras(result)
            extras = (
                np.array(extras)
                if extras
                else np.full((3, pos.shape[1]), np.nan, dtype=np.float32)
            )
            flags = _reflection_flags(result)
            flags = (
                np.array(flags)
                if flags
                else np.full((2, pos.shape[1]), np.nan, dtype=np.float32)
            )
            model = np.array(
                [
                    _nan_array(getattr(result, name, None), pos.shape[1])
                    for name in ("predicted_model_var", "predicted_model_var_photon")
                ],
                dtype=np.float32,
            ).reshape(2, pos.shape[1])
            extras = np.vstack([extras, flags, model])
        else:
            indexed = _to_array(result.indexed_mask, dtype=bool)
            pos = _to_array(result.positions)[indexed].T
            hkl = _to_array(result.hkl, dtype=np.int64)[indexed].T
            zero = np.zeros(pos.shape[1], dtype=np.float32)
            vals = np.array(
                [
                    _to_array(result.intensities)[indexed],
                    _to_array(result.sigmas)[indexed],
                    zero,
                    zero,
                ]
            )
            extras = np.full((7, pos.shape[1]), np.nan, dtype=np.float32)
        # an integrated disk with no usable pixel (sigma 0) is kept, flagged
        keep = np.isfinite(vals[1])
        if result.predicted_hkl is None:
            keep &= vals[1] > 0.0
        return pos[:, keep], hkl[:, keep], vals[:, keep], extras[:, keep]

    def _frame_row(
        self,
        fid: str,
        filename: str,
        event: int,
        frame_index: Optional[int],
        n_peaks: int,
        *,
        indexed: bool,
        scale: Optional[float] = None,
        scale_sigma: Optional[float] = None,
    ) -> tuple:
        return (
            fid,
            None if frame_index is None else int(frame_index),
            filename,
            int(event),
            indexed,
            int(n_peaks),
            None,  # peak_resolution_nm_inv: set from the peaks on flush
            _as_float(scale),
            _as_float(scale_sigma),
            self._energy(filename, event),
            self.rank,
        )

    def _energy(self, filename: str, event: int) -> Optional[float]:
        energies = self._energies.get(filename)
        return None if energies is None else _as_float(energies[event])

    def _crystal_row(
        self,
        result: "IndexResult",
        cid: str,
        fid: str,
        lattice_index: int,
    ) -> tuple:
        recovered = B_to_cell(result.A)
        A = result.A.detach().cpu().tolist()
        # columns of A are the reciprocal basis vectors a*/b*/c* (A^-1 -> nm^-1)
        astar = [A[r][0] * A_INV_TO_NM_INV for r in range(3)]
        bstar = [A[r][1] * A_INV_TO_NM_INV for r in range(3)]
        cstar = [A[r][2] * A_INV_TO_NM_INV for r in range(3)]
        limit = result.diffraction_limit
        drl = limit if (limit is not None and math.isfinite(limit)) else None
        return (
            cid,
            fid,
            int(lattice_index),
            int(result.n_indexed),
            float(result.rmsd),
            None if result.mosaicity is None else math.degrees(result.mosaicity),
            _profile_radius(result),
            _as_float(result.enrichment),
            None if result.n_bright is None else int(result.n_bright),
            _as_float(result.enrich_p),
            drl,
            recovered.a,  # B_to_cell returns edges in Å
            recovered.b,
            recovered.c,
            math.degrees(recovered.alpha),
            math.degrees(recovered.beta),
            math.degrees(recovered.gamma),
            astar[0],
            astar[1],
            astar[2],
            bstar[0],
            bstar[1],
            bstar[2],
            cstar[0],
            cstar[1],
            cstar[2],
        )

    def _emit_unindexed(self) -> None:
        assert self._conn is not None
        lo, hi = self._frame_range if self._frame_range is not None else (None, None)
        for start, stop, fname in self._ranges:
            for event in range(stop - start):
                idx = start + event
                if lo is not None and hi is not None and not (lo <= idx < hi):
                    continue
                if idx in self._seen:
                    continue
                filename, physical_event = self._locate(idx)
                self._frame_rows.append(
                    _unindexed_frame_row(
                        frame_id(filename, physical_event),
                        idx,
                        filename,
                        physical_event,
                        self._energy(filename, physical_event),
                        rank=self.rank,
                    )
                )
                if len(self._frame_rows) >= _FLUSH_ROWS:
                    self._flush()

    def _flush(self) -> None:
        assert self._conn is not None
        self._conn.execute("BEGIN TRANSACTION")
        try:
            self._flush_rows()
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _flush_rows(self) -> None:
        assert self._conn is not None
        peaks, recips = self._peak_table()
        i = _FRAME_COLUMNS.index("peak_resolution_nm_inv")
        frames = [
            (*row[:i], recip, *row[i + 1 :])
            for row, recip in zip(self._frame_rows, recips.tolist())
        ]
        frames += self._frame_rows[len(recips) :]
        for table, columns in (
            ("frames", _columns(_FRAME_COLUMNS, frames)),
            ("crystals", _columns(_CRYSTAL_COLUMNS, self._crystal_rows)),
            ("reflections", self._refl_table()),
            ("peaks", peaks),
            ("null_boxes", self._null_table()),
        ):
            if columns:
                self._insert(table, columns)
        self._frame_rows.clear()
        self._crystal_rows.clear()
        self._refl_chunks.clear()
        self._peak_chunks.clear()
        self._null_chunks.clear()
        self._recip_scale.clear()
        self._n_refl = self._n_peak = 0

    def _peak_table(self) -> tuple[dict, np.ndarray]:
        if not self._peak_chunks:
            return {}, np.zeros(0)
        fid, chunks = zip(*self._peak_chunks)
        n = [c.shape[1] for c in chunks]
        row, col, intensity, nmask = np.concatenate(chunks, axis=1)
        recip = self._recips(fid, n, row, col)
        has = np.array(n) > 0
        starts = (np.cumsum(n) - n)[has]
        recips = np.zeros(len(n))
        recips[has] = np.fmax(0.0, np.fmax.reduceat(recip, starts))
        columns = (
            np.repeat(fid, n),
            col + 0.5,
            row + 0.5,
            intensity,
            recip,
            self._panels_for(col, row),
            _int_column(nmask),
        )
        return dict(zip(_PEAK_COLUMNS, columns)), recips

    def _refl_table(self) -> dict:
        if not self._refl_chunks:
            return {}
        cid, fid, pos, hkl, vals, extras = zip(*self._refl_chunks)
        n = [p.shape[1] for p in pos]
        row, col = np.concatenate(pos, axis=1)
        n_pix, bg_model, bg_var, n_masked, n_overlap, model_var, model_var_photon = (
            np.concatenate(extras, axis=1)
        )
        recorded = ~np.isnan(n_pix)
        columns = (
            np.repeat(cid, n),
            np.repeat(fid, n),
            *np.concatenate(hkl, axis=1),
            *np.concatenate(vals, axis=1),
            col + 0.5,
            row + 0.5,
            self._panels_for(col, row),
            self._recips(fid, n, row, col),
            (np.where(recorded, n_pix, 0).astype(np.int64), recorded),
            (bg_model, np.isfinite(bg_model)),
            (bg_var, np.isfinite(bg_var)),
            _int_column(n_masked),
            _int_column(n_overlap),
            (model_var, np.isfinite(model_var)),
            (model_var_photon, np.isfinite(model_var_photon)),
        )
        return dict(zip(_REFLECTION_COLUMNS, columns))

    def _null_table(self) -> dict:
        if not self._null_chunks:
            return {}
        fid, chunks = zip(*self._null_chunks)
        n = [c.shape[1] for c in chunks]
        row, col, npix, nmask, bg_model, excess, model_var, model_var_photon = (
            np.concatenate(chunks, axis=1)
        )
        columns = (
            np.repeat(fid, n),
            col + 0.5,
            row + 0.5,
            self._panels_for(col, row),
            _int_column(npix),
            _int_column(nmask),
            (bg_model, np.isfinite(bg_model)),
            (excess, np.isfinite(excess)),
            (model_var, np.isfinite(model_var)),
            (model_var_photon, np.isfinite(model_var_photon)),
        )
        return dict(zip(_NULL_BOX_COLUMNS, columns))

    def _panels_for(self, fs: np.ndarray, ss: np.ndarray) -> np.ndarray:
        if not self._panels:
            return np.full(len(fs), self.panel)
        name, min_fs, max_fs, min_ss, max_ss = map(np.array, zip(*self._panels))
        fs, ss = fs[:, None], ss[:, None]
        inside = (min_fs <= fs) & (fs <= max_fs) & (min_ss <= ss) & (ss <= max_ss)
        return np.where(inside.any(axis=1), name[inside.argmax(axis=1)], self.panel)

    def _insert(self, table: str, columns: dict) -> None:
        assert self._conn is not None
        cols = [c if isinstance(c, tuple) else (c, None) for c in columns.values()]
        n = len(cols[0][0])
        nan = np.zeros(n, dtype=bool)
        for values, valid in cols:
            if values.dtype.kind == "f":
                nan |= np.isnan(values) if valid is None else np.isnan(values) & valid
        names = ", ".join(columns)
        # A numpy scan reads NaN as NULL, so rows with a NaN to keep are bound singly
        start = 0
        for stop in (*np.flatnonzero(nan), n):
            if stop > start:
                data, select = {}, []
                for i, (values, valid) in enumerate(cols):
                    data[f"v{i}"] = values[start:stop]
                    if valid is None:
                        select.append(f"v{i}")
                    else:
                        data[f"ok{i}"] = valid[start:stop]
                        select.append(f"CASE WHEN ok{i} THEN v{i} END")
                self._conn.register("buf", data)
                try:
                    self._conn.execute(
                        f"INSERT INTO {table} ({names}) "
                        f"SELECT {', '.join(select)} FROM buf"
                    )
                finally:
                    self._conn.unregister("buf")
            if stop < n:
                self._conn.execute(
                    f"INSERT INTO {table} ({names}) VALUES ({', '.join('?' * len(cols))})",
                    [
                        v[stop].item() if ok is None or ok[stop] else None
                        for v, ok in cols
                    ],
                )
            start = stop + 1


def _to_array(t, n: int = 0, dtype=np.float32) -> np.ndarray:
    if t is None:
        return np.zeros(n, dtype=dtype)
    return t.detach().cpu().numpy().astype(dtype)


def _null_box_host(boxes: dict) -> np.ndarray:
    # a frame's null boxes as one (8, K) float32 array, rows as _NULL_BOX_COLUMNS
    pos = boxes["positions"]
    cols = [
        pos[:, 0],
        pos[:, 1],
        boxes["n_pixels"],
        boxes["n_masked"],
        boxes["background_model"],
        boxes["excess"],
        boxes["model_var"],
        boxes["model_var_photon"],
    ]
    return np.stack([_to_array(c).astype(np.float32).reshape(-1) for c in cols])


def _reflection_extras(result) -> tuple:
    cols = (
        result.predicted_n_pixels,
        result.predicted_bg_model,
        result.predicted_bg_model_var,
    )
    if any(c is None for c in cols):
        return ()
    return tuple(c.detach().cpu().tolist() for c in cols)


def _nan_array(t, n: int) -> np.ndarray:
    return np.full(n, np.nan, dtype=np.float32) if t is None else _to_array(t)


def _int_column(values: np.ndarray) -> tuple:
    # float array with NaN for NULL -> (int64 values, valid) for _insert
    ok = np.isfinite(values)
    return np.where(ok, values, 0).astype(np.int64), ok


def _columns(names: tuple, rows: list) -> dict:
    # rows of Python values (None is NULL) -> arrays, or (array, valid) with NULLs
    columns = {}
    for name, values in zip(names, zip(*rows)):
        valid = np.array([v is not None for v in values])
        zero = type(next((v for v in values if v is not None), 0.0))()
        array = np.array([zero if v is None else v for v in values])
        columns[name] = array if valid.all() else (array, valid)
    return columns


def _probixi_version() -> Optional[str]:
    # The source tree's own version: installed metadata can belong to another checkout
    return __version__


def _as_float(value) -> Optional[float]:
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _unindexed_frame_row(
    fid: str, idx: int, fname: str, event: int, energy=None, rank=0
) -> tuple:
    row: list = [None] * len(_FRAME_COLUMNS)
    row[:5] = (fid, int(idx), fname, int(event), False)
    row[_FRAME_COLUMNS.index("photon_energy_eV")] = energy
    row[_FRAME_COLUMNS.index("rank")] = int(rank)
    return tuple(row)


MODEL_VAR_SAMPLE = 2_000_000
MODEL_VAR_SEED = 1988
MODEL_VAR_MIN_OBS = 1000
MODEL_VAR_RANGE = (0.05, 20.0)
MODEL_VAR_ITERS = 8


def _robust_sd(z: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(z - np.median(z))))


def fit_model_var_scale(
    intensity_model: np.ndarray,
    var_bg: np.ndarray,
    gain: float,
) -> Optional[float]:
    # sigma^2 = k var_bg + gain max(I, 0), in ADU; the sample must carry little signal
    im = np.asarray(intensity_model, dtype=np.float32)
    vb = np.asarray(var_bg, dtype=np.float32)
    ok = np.isfinite(im) & np.isfinite(vb) & (vb > 0)
    im, vb = im[ok], vb[ok]
    if im.size < MODEL_VAR_MIN_OBS:
        return None
    poisson = float(gain) * np.clip(im, 0.0, None)
    k = 1.0
    for _ in range(MODEL_VAR_ITERS):
        s = _robust_sd(im / np.sqrt(k * vb + poisson))
        if not s > 0:
            return None
        k_new = min(max(k * s * s, MODEL_VAR_RANGE[0]), MODEL_VAR_RANGE[1])
        done = abs(k_new - k) < 1e-4 * k
        k = k_new
        if done:
            break
    return k


RUN_LIMIT_QUANTILE = 0.1


def run_resolution_limit(conn) -> Optional[float]:
    # Run resolution in Å, a quantile in d of the crystals' limits; TorchSX's --dmin
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if "crystals" not in tables:
        return None
    row = conn.execute(
        "SELECT quantile_cont(10.0 / diffraction_limit_nm_inv, ?) FROM crystals "
        "WHERE diffraction_limit_nm_inv > 0",
        [RUN_LIMIT_QUANTILE],
    ).fetchone()
    return float(row[0]) if row and row[0] else None


_MODEL_VAR_COLUMNS = {
    "bg_model_var_scale": "DOUBLE",
    "bg_model_var_dmin_A": "DOUBLE",
    "bg_model_var_ref": "VARCHAR",
    "bg_model_var_alpha": "DOUBLE",
    "bg_model_var_n_ref": "BIGINT",
}


def _add_model_var_columns(conn) -> None:
    for col, typ in _MODEL_VAR_COLUMNS.items():
        conn.execute(f"ALTER TABLE integration ADD COLUMN IF NOT EXISTS {col} {typ}")


def calibrate_model_variance(
    conn,
    *,
    alpha: Optional[float] = MODEL_VAR_ALPHA,
) -> Optional[float]:
    # k comes from unmasked reflections past their crystal's limit, to the run's limit
    tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
    if not {"integration", "reflections", "crystals"} <= tables:
        return None
    _add_model_var_columns(conn)
    row = conn.execute(
        "SELECT adu_per_photon, bg_annulus_pixels, bg_model_var_scale "
        "FROM integration LIMIT 1"
    ).fetchone()
    if row is None:
        return None
    gain, n_bg, done = row
    if done is not None:
        return float(done)
    if not n_bg or n_bg <= 0 or not gain or gain <= 0:
        return None
    cut = run_resolution_limit(conn)
    if not cut or cut <= 0:
        return None
    k = None
    for a in (alpha, None) if alpha is not None else (None,):
        gate, params = ("", []) if a is None else ("AND c.enrich_p <= ?", [float(a)])
        ref = conn.execute(
            f"""
            SELECT im, vb FROM (
                SELECT r.intensity + r.n_pixels * r.background - r.background_model AS im,
                       r.background_model_var * (1 + ? / r.n_pixels) AS vb
                FROM reflections r JOIN crystals c USING (crystal_id)
                WHERE c.diffraction_limit_nm_inv > 0
                  AND r.resolution_nm_inv > c.diffraction_limit_nm_inv
                  AND r.resolution_nm_inv <= ? {gate}
                  AND r.n_pixels > 0 AND r.background_model IS NOT NULL
                  AND r.background_model_var > 0
                  AND coalesce(r.n_masked, 0) = 0 AND coalesce(r.n_overlap, 0) = 0
            ) AS past_limit
            USING SAMPLE reservoir({MODEL_VAR_SAMPLE} ROWS) REPEATABLE ({MODEL_VAR_SEED})
            """,
            [float(n_bg), 10.0 / float(cut), *params],
        ).fetchnumpy()
        k = fit_model_var_scale(ref["im"], ref["vb"], float(gain))
        if k is not None:
            break
    if k is None:
        return None
    if a is None and alpha is not None:
        warnings.warn(
            f"Fewer than {MODEL_VAR_MIN_OBS} reference reflections lie on lattices "
            f"with enrich_p <= {alpha:g}. The model variance is fitted on every lattice."
        )
    conn.execute(
        "UPDATE reflections SET background_model_var = background_model_var * ? "
        "WHERE background_model_var IS NOT NULL",
        [k],
    )
    conn.execute(
        "UPDATE integration SET bg_model_var_scale = ?, bg_model_var_dmin_A = ?, "
        "bg_model_var_ref = ?, bg_model_var_alpha = ?, bg_model_var_n_ref = ?",
        [
            k,
            float(cut),
            "all" if a is None else "enrich_pass",
            None if a is None else float(a),
            int(ref["im"].size),
        ],
    )
    return k


def recalibrate_model_variance(
    conn, *, alpha: Optional[float] = MODEL_VAR_ALPHA
) -> Optional[float]:
    """Undo the recorded model-variance scale and fit it again.

    Divides ``background_model_var`` by ``integration.bg_model_var_scale``,
    clears the record and calls :func:`calibrate_model_variance`, all in one
    transaction. A database with an ``error_model`` gets it fitted again, with
    the signal gain it records.

    Parameters
    ----------
    conn : duckdb.DuckDBPyConnection
        Writable connection to a probixi database, outside a transaction.
    alpha : float or None, default 1e-3
        Largest ``enrich_p`` of a reference lattice. None uses every lattice.

    Returns
    -------
    float or None
        The new scale, or None when nothing could be fitted.
    """
    conn.execute("BEGIN TRANSACTION")
    try:
        _add_model_var_columns(conn)
        row = conn.execute(
            "SELECT bg_model_var_scale FROM integration LIMIT 1"
        ).fetchone()
        if row and row[0]:
            conn.execute(
                "UPDATE reflections SET background_model_var = background_model_var / ? "
                "WHERE background_model_var IS NOT NULL",
                [row[0]],
            )
            cleared = ", ".join(f"{col} = NULL" for col in _MODEL_VAR_COLUMNS)
            conn.execute(f"UPDATE integration SET {cleared}")
        k = calibrate_model_variance(conn, alpha=alpha)
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        if "error_model" in tables:
            from .errmodel import calibrate_error_model

            gain = conn.execute(
                "SELECT signal_gain FROM error_model LIMIT 1"
            ).fetchone()
            calibrate_error_model(
                conn, signal_gain=gain[0] if gain else None, alpha=alpha
            )
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    return k

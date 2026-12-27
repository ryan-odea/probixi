# Getting started

A run requires a list of files, the detector geometry, and an approximate unit cell. The noise model, the detection threshold, and the integration aperture are learned from the data.

## Command-line interface

```bash
probixi -i files.lst -g my_geometry.geom -p my_unit.cell -o output.db
```

- `-i` is a CrystFEL list file of HDF5 or CXI inputs.
- `-g` is a CrystFEL geometry file.
- `-p` is a CrystFEL cell file. It only has to be approximate, because `probixi` re-centres it on the refined cells of the first lattices.
- `-o` sets the output, and its extension sets the format: `.stream` writes a CrystFEL stream, and `.db` or `.duckdb` a DuckDB database.
- `--mask` names the HDF5 file that holds the bad-pixel mask and overrides the geometry's `mask_file`. Use it when the list names the `_data_*.h5` files of an Eiger run and the mask is in the master file, or when the geometry's mask path no longer resolves ([Inputs and outputs](../overview/io.md)).

The device defaults to `auto`, which picks CUDA, then Apple MPS, then CPU.

### Calibration

| Option | Default | Effect |
| --- | --- | --- |
| `--seed-frames` | 32 | Frames drawn at random to calibrate the noise model and threshold. More frames steady the estimate. They come from the first files, as many as it takes to hold them, or with `--random-read` from the whole run. |
| `--target-noise-peaks` | auto | Noise budget: spurious detections allowed on a signal-free frame. `auto` is 1.25 per million valid pixels, about 5 on a 4-megapixel detector. Lower is stricter, higher more sensitive. |
| `--warmup-frames` | 16 | Frames seen before pixels with zero variance are masked as dead. |
| `--noise-decay` | 1 | Weight of the running background statistics. 1 averages the whole run, and d < 1 remembers about 1/d frames, for a sample or beam that changes within the run. |
| `--recalibrate-every` | off | Rebuild the calibration every N input frames and freeze the statistics in between, for a run that spans an abrupt change such as a jet restart. 0 freezes the initial estimate for the whole run. |
| `--noise-mode` | `online` | `online` keeps updating the background after calibration; `per_frame` rebuilds it for each frame. |
| `--flux-variance` | auto | Scale the noise with each frame's own level. Calibration turns it on when the background level changes between shots beyond photon noise, as at free-electron lasers. `--no-flux-variance` forces it off ([Variable flux](variable_flux.md)). |
| `--flux-var-floor` | 0.15 | Lower bound on the flux-scaled variance, as a fraction of the running variance. |
| `--force-all` | off | Let blank shots train the background too, in the fit of each file and in the running statistics. By default a frame below a tenth of the usual level is left out. |
| `--accelerated-calibration` / `--reference-calibration` | accelerated | Calibrate on the kernels the search uses (Triton on CUDA), or on the reference kernels, reproducible bit for bit. |
| `--random-seed` | 1988 | Seed for the random draw of calibration and aperture frames, and of the reflections that check a database's error model. Every other draw has a fixed seed, so a run is fully specified by its inputs, the `probixi` version, and this seed. |

The default reads the run file by file and gives each frame its own radial background ([details](../overview/peakfinding.md#file-by-file-a-background-per-file-and-per-frame)). Some options belong to the running model and change nothing until it is switched on:

| Option | Takes effect with |
| --- | --- |
| `--noise-decay`, `--warmup-frames` | `--no-radial-noise` |
| `--flux-variance`, `--flux-var-floor` | `--no-radial-noise` |
| `--noise-mode per_frame` | `--no-radial-noise`; next to no effect otherwise |
| `--cell-calibrate-after` | `--random-read` |

### Indexing and integration

| Option | Default | Effect |
| --- | --- | --- |
| `--enrich-gate` | off | Drop lattices whose predicted spots land on signal no more often than chance. Recommended on strong data ([Strong diffraction](good_diffraction.md)). |
| `--enrich-alpha` | 0.001 | Largest chance probability a lattice may have under `--enrich-gate`. |
| `--aperture` | `auto` | Integration disk. `snr` maximises the background-limited signal-to-noise ratio, `flux` captures the whole spot, and `auto` keeps `snr` unless it biases intensities differently between crystals by more than the extra background noise of the `flux` disk. |
| `--disk` | `auto` | Signal disk across resolution. `shell` grows the disk with resolution for reflections integrated at their predicted position, and `fixed` integrates every reflection with one disk. `auto` is `shell` for a database and `fixed` for a stream, whose header states a single disk. |
| `--int-radius` | calibrated | `R_DISK,R_IN,R_OUT` in pixels: disk, inner-annulus and outer-annulus radius, in place of the calibrated radii. It fixes the disk. Give every part of a split run the same radii. |
| `--max-lattices` | `auto` | Lattices to search per frame. Indexed peaks are removed between passes. `auto` is 3 for a `.db` output and 1 otherwise. A database records the enrichment of every lattice, and TorchSX reads a second or third lattice of a frame only when its `enrich_p` is at most 1e-10. |
| `--cell-calibrate` / `--no-cell-calibrate` | on | Re-centre the target cell on the median refined cell at calibration, and with `--random-read` at most twice more during the run. |
| `--cell-calibrate-after` | 200 | Accepted lattices pooled before each re-centring during a run with `--random-read`. |
| `--no-refine-cell` | off | Hold every crystal at the target cell and refine the orientation only. |
| `--batch-size` | 8 | Frames per batched refinement pass and per GPU call of the background fit. A smaller value saves GPU memory. |

### Run control and output

| Option | Effect |
| --- | --- |
| `--peaks-only` | Peakfinding only, with no cell. `-o` is then a directory of CXI peak files for `indexamajig --peaks=cxi`, or a DuckDB file. |
| `--random-read` | Calibrate on frames drawn at random from the whole run and fit the background once for it. By default the run is read file by file: the run constants come from the first files, as many as hold the `--seed-frames`, or from the first of each `--recalibrate-every` block, and the background is fitted to each file on its own frames ([File by file](../overview/peakfinding.md#file-by-file-a-background-per-file-and-per-frame)). |
| `--radial-noise` / `--no-radial-noise` | Model each frame's background as its own radial profile over a per-pixel model (on), or keep the per-pixel model alone (off). |
| `--start`, `--stop` | Frame range, start inclusive and stop exclusive. |
| `--device` | Torch device, for example `cuda`, `cuda:1`, `mps`, or `cpu`. |
| `--gpus N`, `--devices` | Split the run into contiguous blocks across N GPUs, or an explicit device list, and merge the outputs in order. Calibration runs once, and every worker starts from it. |
| `--workers-per-gpu` | Workers on each device, `1` by default. `auto` starts as many as fit in the free GPU memory after calibration, at most one per two CPU cores and one per 2000 frames. The workers start while the calibration runs. Reading file by file, they give the result of a single run. With `--random-read` the result differs slightly, because the workers re-centre the cell together and a single run on its own first lattices: every 32 frames each worker passes on the lattices it accepted, and all workers take the re-centred cell once 200 lattices are pooled, for two rounds or at most 1500 frames per worker. They meet at fixed frame counts, so a repeated run gives the same result. With `--random-read --no-radial-noise` each worker also first updates its noise model on the frames before its block, which a single run would have seen by then. A prefix of more than 500 frames is sampled in 20 runs of 25 frames spread across it and weighted as the whole prefix. Several workers on one CUDA device need a CUDA MPS daemon, described below. |
| `--threads-per-worker` | CPU threads per GPU worker. |
| `--panel` | Panel name for peaks that fall outside every geometry panel. Default `0`. |
| `--gif` | Write an animation of the noise model over the first `--seed-frames` frames of the run. |
| `--render`, `--render-out` | Draw one frame (an index, `filename//event`, or `filename tag-N//`) with its peaks and predicted reflections. |
| `-q`, `--quiet` | Suppress the progress line. |

### Several workers on one GPU

Processes that share a CUDA device take turns on it unless a CUDA Multi-Process Service (MPS) daemon runs. On one GH200, four workers processed 64 frames per second without the daemon and 116 with it, with identical results. `probixi` warns when workers share a device and it finds no daemon. Start the daemon before the run and stop it afterwards.

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/pipe
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
probixi -i files.lst -g detector.geom -p sample.cell -o run.duckdb --device cuda --workers-per-gpu 7
echo quit | nvidia-cuda-mps-control
```

Both directories belong on a disk of the node, because the control pipe is a socket. The daemon numbers the devices it was started with from 0. A daemon started with `CUDA_VISIBLE_DEVICES=2` serves that GPU as device 0, and `probixi` must then run with `CUDA_VISIBLE_DEVICES=0`. A daemon started without `CUDA_VISIBLE_DEVICES` keeps the numbering of the node.

## Run diagnostics

- `--gif noise.gif` animates the running mean, its radial profile, and the per-batch drift over the first frames of the run. Structure that persists in the drift panel is not absorbed by the model.
- After calibration `probixi` prints one line with the calibrated quantities. A `var_scale` far from 1 means the raw per-pixel variance did not match the background scatter. An `mf_threshold` of 8.0, the top of its search range, means no seed frame looked signal-free; the usual cause is structure the model does not capture.
- `--render 1234 --render-out frame.png` overlays detected peaks (open circles) and predicted reflections (crosses) on one frame. It runs directly after calibration, and without `-o` the run stops there.
- Every indexed crystal carries its `enrichment` and `enrich_p` in the output, gated or not. A distribution centred near 1 means the lattices are no better than chance.

## Output formats

A `.stream` is a standard CrystFEL stream, read by `partialator` and `process_hkl`.

> NOTE: The stream output may be deprecated in favour of the database. It exists to compare `probixi` one-to-one with CrystFEL pipelines.

A `.db` or `.duckdb` output is a [DuckDB](https://duckdb.org/) database with one row per file-event in `frames`, one per lattice in `crystals`, and the integrated `reflections` and searched `peaks` ([schema](../overview/io.md#database)). The indexing rate is `SELECT AVG(indexed::INT) FROM frames`.

## Python interface

The CLI wraps `probixi.Probixi`. A run constructs the pipeline, calibrates it, and drains the stream. `by_file` and `radial_noise` are on in the CLI and off by default in Python.

```python
from probixi import Probixi

pipe = Probixi(
    list_file="files.lst",
    geometry_file="my_geometry.geom",
    cell_file="my_unit.cell",
    device="cuda",
    by_file=True,
    radial_noise=True,
)

pipe.calibrate(n_seed=32)

# with by_file the frames are a range, which the pipeline reads file by file
stream = pipe.index_stream(range(pipe.metadata.n_frames), batch_size=8)
n = stream.to_db(
    "output.db",
    geometry=pipe.geometry,
    cell=pipe.target_cell,
    geometry_file="my_geometry.geom",
    files=pipe.metadata.files,
)
print(f"indexed {n} frame(s)")
```

`index_stream` returns a lazy `IndexStream`: nothing is read or indexed until it is drained with `to_db`, `to_stream`, `collect`, or a loop. Each `IndexResult`, and every tensor it carries, stays on the configured device, and only the writers move data off it. A stream can be drained once.

Some settings have no command-line option:

| Setting | Default | Effect |
| --- | --- | --- |
| `Probixi(radial_frames=...)` | 400 | Most frames that fit the per-pixel part of the noise model: spread over each file, or drawn from the whole run without `by_file`. More frames steady it and take longer. |
| `Probixi(fit_batch=...)` | 16 | Frames per GPU call of that fit. The CLI passes `--batch-size`. |
| `RefineConfig(min_indexed=...)` | 6 | Fewest peaks a lattice must index. With several lattices per frame, also the fewest that must be left for another search. |

"""E12 on Modal -- CPU fan-out, not GPU.

The needle tracker is a poor GPU target: the per-frame MAP is warm-started and
irreducibly serial, the only batch dimension is `n_seg` in [8, 32], and roughly
350 of the ~410 aten dispatches per optimiser iteration touch tensors of <= 180
elements, so a device port is launch-bound rather than FLOP-bound.  What the
experiments DO have is ~240 completely independent `track()` calls.  So this
fans out over CPU workers.

    modal run experiments/modal_fanout.py --smoke              # 4 jobs
    modal run experiments/modal_fanout.py --seeds 10           # the 10-seed sweep
    modal run experiments/modal_fanout.py --sweep --seeds 2 \
        --methods detector,geometry,gated                      # 3c, 300 jobs

Results are written locally to results/exp12_fanout.json (or, with `--sweep`,
results/exp13_clinical_sweep.json) in the same schema the local driver
(`fanout.py`) produces, so the two are interchangeable -- `fanout.py --sweep`
runs the same grid on local cores.
"""
from __future__ import annotations

import json
import os
import pathlib
import time

import modal

HERE = pathlib.Path(__file__).parent.resolve()
PKG = HERE.parent / "gr24_needle"


def _find_lib() -> pathlib.Path:
    """Mirror of gr24_needle._lib.find_library, duplicated on purpose.

    This module is imported by Modal's LOCAL entrypoint, in an interpreter that
    need not have torch, so it cannot import the package to reuse the real one.
    Keep the two in step.
    """
    env = os.environ.get("GRASSMANN_GR24")
    if env and (pathlib.Path(env) / "grassmann" / "__init__.py").is_file():
        return pathlib.Path(env) / "grassmann"
    for base in [HERE, *HERE.parents]:
        for cand in (base / "grassmann-gr24", base / "gr24" / "grassmann-gr24"):
            if (cand / "grassmann" / "__init__.py").is_file():
                return cand / "grassmann"
    # Not found.  This module is imported BOTH locally (to build the image and
    # resolve the mounts) and inside the container (Modal imports the app
    # module there too).  In the container the library has already been copied
    # to /root/grassmann by the image build and there is no grassmann-gr24
    # directory to find, so raising here would kill every job -- which it did.
    # Only a local failure is a real one.
    if getattr(modal, "is_local", lambda: True)():
        raise FileNotFoundError(
            "grassmann-gr24 not found; set GRASSMANN_GR24 or clone it beside "
            f"this repository (searched every ancestor of {HERE})")
    return pathlib.Path("/root/grassmann")


LIB = _find_lib()

image = (
    modal.Image.debian_slim(python_version="3.12")
    # CPU wheels only -- the CUDA build is ~2 GB and nothing here uses a device.
    .run_commands("pip install --index-url https://download.pytorch.org/whl/cpu "
                  "torch==2.2.2")
    .pip_install("numpy<2")
    # `gr24_needle/_lib.py` resolves the library by relative path and falls back
    # to whatever is importable, so putting `grassmann` next to it on /root is
    # enough -- no edit to the package required.
    .add_local_dir(str(PKG), remote_path="/root/gr24_needle")
    .add_local_dir(str(LIB), remote_path="/root/grassmann")
    .add_local_file(str(HERE / "fanout.py"), remote_path="/root/fanout.py")
)

app = modal.App("gr24-needle-fanout", image=image)


@app.function(cpu=1.0, timeout=3600, retries=1)
def run_job(job: dict) -> dict:
    import sys
    sys.path.insert(0, "/root")
    from fanout import run_one
    try:
        return run_one(**job)
    except Exception as exc:                 # a dead arm must not kill the sweep
        return dict(error=f"{type(exc).__name__}: {exc}", **job)


@app.local_entrypoint()
def main(seeds: int = 10, regimes: str = "", methods: str = "",
         frames: int = 50, iters: int = 50, smoke: bool = False,
         sig_endpoint: float = 0.25, vis_floor: float = 0.1,
         sweep: bool = False, out: str = "", regime: str = "in_plane",
         incls: str = "10,20,30,40,52", azims: str = "0,2,5,10,20",
         radii: str = "0.35,0.64", sigma_elevs: str = "", depths: str = ""):
    import sys
    sys.path.insert(0, str(HERE))
    from fanout import (REGIMES, METHODS, build_jobs, build_sweep, describe,
                        summarise, summarise_sweep)

    def floats(v):
        return [float(x) for x in v.split(",") if x.strip()]

    if smoke:
        seeds, regimes, frames, iters = 1, "in_plane", 8, 12
    rg = regimes.split(",") if regimes else list(REGIMES)
    mt = methods.split(",") if methods else list(METHODS)
    grid = None
    if sweep:
        # 3c: inclination x azimuth x gauge, and optionally the probe's
        # elevational beam width and imaging depth.  Inclination drives the
        # specular dropout; azimuth drives F14's 1/sin lever; gauge is 22G vs
        # 18G.  The grid is multiplicative -- 5 x 5 x 2 x 2 seeds x 3 methods
        # is already 300 tracks and ~7 CPU-hours.
        grid = dict(regime=regime, incls=floats(incls), azims=floats(azims),
                    radii=floats(radii),
                    sigma_elevs=floats(sigma_elevs) or [None],
                    depths=floats(depths) or [None])
        jobs = build_sweep(range(1, seeds + 1), mt,
                           incls=grid["incls"], azims=grid["azims"],
                           radii=grid["radii"], regime=regime,
                           sigma_elevs=grid["sigma_elevs"],
                           depths=grid["depths"],
                           n_frames=frames, iters=iters,
                           sig_endpoint=sig_endpoint, vis_floor=vis_floor)
    else:
        jobs = build_jobs(range(1, seeds + 1), rg, mt, n_frames=frames,
                          iters=iters, sig_endpoint=sig_endpoint,
                          vis_floor=vis_floor)

    print(f"{len(jobs)} jobs -> Modal"
          + (f"  (3c clinical sweep on `{regime}`: "
             f"{len(grid['incls'])} incl x {len(grid['azims'])} azim x "
             f"{len(grid['radii'])} gauge x {seeds} seeds x {len(mt)} methods)"
             if sweep else
             f" ({len(rg)} regimes x {seeds} seeds x {len(mt)} methods)"))
    t0 = time.perf_counter()
    rows = []
    for i, row in enumerate(run_job.map(jobs), 1):
        rows.append(row)
        tag = row.get("error", f"{row['tip_med']:.2f} mm")
        print(f"  [{i:3d}/{len(jobs)}] {describe(row):24s} seed{row['seed']:<3d} "
              f"{row['method']:9s} {tag}", flush=True)
    wall = time.perf_counter() - t0

    dest = (pathlib.Path(out) if out else HERE.parent / "results" /
            ("exp13_clinical_sweep.json" if sweep else "exp12_fanout.json"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Record the grid that was actually run.  The first sweep recorded
    # `regimes` as all six while running only `in_plane`, which reads as a
    # six-regime result it is not.
    cfg = dict(seeds=seeds, methods=mt, frames=frames, iters=iters,
               sig_endpoint=sig_endpoint, vis_floor=vis_floor, backend="modal",
               sweep=sweep)
    cfg.update(grid if sweep else dict(regimes=rg))
    payload = dict(config=cfg, rows=rows,
                   summary=(summarise_sweep(rows) if sweep else summarise(rows)),
                   wall_s=wall)
    dest.write_text(json.dumps(payload, indent=1))
    n_err = sum(1 for r in rows if "error" in r)
    print(f"\n{len(rows)} rows ({n_err} errors) in {wall:.0f} s -> {dest}")

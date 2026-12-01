"""Step 4 -- an INDEPENDENT forward model, to test the circularity.

The deepest criticism of this study is in its own limitations section: in four of
six regimes the tracker fits the very model that generated the data, so the
likelihood is correctly specified and the MAP estimator is being flattered.  No
amount of extra synthetic data fixes that; the fix is to generate images with
physics the tracker does not know about -- attenuation, reverberation, real
scattering, a diffracting elevational beam -- and see what survives.

Three stages, all driven from here (the physics is in `wavesim.py`):

    modal run modal_wavesim.py --probe                 # toolchain: imports, ldd
    modal run modal_wavesim.py --demo kwave            # one tiny 2-D run
    modal run modal_wavesim.py --calib [--small]       # point targets: PSF,
                                                       #   elevational beam, timing
    modal run --detach modal_wavesim.py --sequence in_plane,oblique --seeds 1 --frames 50
                                                       # render + beamform + track
    modal run modal_wavesim.py --status                # progress of that run
    modal run modal_wavesim.py --fetch                 # pull results/ down

`--sequence` spawns ONE orchestrating container on Modal (`pipeline`) and
returns; nothing depends on this machine afterwards -- it can sleep.  (Two
runs died because the laptop slept while the local entrypoint was the
orchestrator: Modal stops an app whose client disconnects.)  The pipeline
runs the kinematics in the torch image (CPU), one k-Wave transmit per frame on
a GPU, beamforms on CPU workers, normalises, writes
results/exp15_kwave/<regime>_s<seed>.npz to a Modal Volume, then tracks the
k-Wave frames AND the matched synthetic frames with the same tracker code and
writes results/exp15_kwave_tracks.json there.  `--fetch` mirrors the Volume's
results/ into the local results/.  `--push-raw` uploads a local raw/ cache of
transmits first so they are not re-rendered.

k-Wave is the credible backend -- it is the standard in the ultrasound community
and "validated against k-Wave" is a sentence a reviewer recognises.  j-Wave is a
fallback that currently does not install (see `jwave_image`).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import modal

HERE = pathlib.Path(__file__).parent.resolve()
RESULTS = HERE.parent / "results"

kwave_image = (
    modal.Image.debian_slim(python_version="3.11")
    # libgomp1: the k-Wave C++ binaries are OpenMP-linked.
    # libgl1/libglib2.0-0: k-wave-python pulls opencv-python, whose import
    # needs libGL even though nothing here draws anything.
    # libhdf5-dev: the OMP solver is dynamically linked against
    # libhdf5_serial.so.103 and libhdf5_serial_hl.so.100 (ldd in probe_kwave);
    # without them the binary exits 127 before reading its input file.
    .apt_install("wget", "libgomp1", "libgl1", "libglib2.0-0", "libhdf5-dev")
    # No numpy pin here: k-wave-python pulls opencv-python, which requires
    # numpy>=2, and this container never imports gr24_needle.
    .pip_install("k-wave-python==0.6.2", "matplotlib")
    .add_local_file(str(HERE / "wavesim.py"), remote_path="/root/wavesim.py")
)

jwave_image = (
    modal.Image.debian_slim(python_version="3.11")
    # jwave 0.2.1 is incompatible with current jax ('Function' object has no
    # attribute 'default_params', a jaxdf/equinox drift), and pinning jax back
    # to 0.4.23 fails to resolve on py3.11.  Left unpinned and OFF by default;
    # k-Wave is the credible backend and this is only a fallback.
    .pip_install("jax[cpu]", "jwave==0.2.1", "matplotlib")
)

# The torch image of the fan-out driver: gr24_needle + grassmann + fanout.py.
# Imported for its image only; its App object stays in its own namespace.
# Modal imports this module inside every container too, and modal_fanout.py is
# not mounted there, so only resolve the real image locally; in the container
# the decorator argument is never used (the function is already registered).
if modal.is_local():
    sys.path.insert(0, str(HERE))
    from modal_fanout import image as torch_image   # noqa: E402
else:
    torch_image = modal.Image.debian_slim()

app = modal.App("gr24-needle-wavesim")

# Everything the pipeline writes goes here, so the run survives this machine.
vol = modal.Volume.from_name("gr24-needle-wavesim-results", create_if_missing=True)
VOL = pathlib.Path("/vol")


# --------------------------------------------------------------------------- #
#  Toolchain probes (kept: they are the record of what runs where)
# --------------------------------------------------------------------------- #

@app.function(image=kwave_image, cpu=2.0, timeout=1800)
def probe_kwave() -> dict:
    """Does k-wave-python import, and are its binaries present and runnable?"""
    out = {"backend": "k-wave-python"}
    try:
        import kwave
        out["version"] = getattr(kwave, "__version__", "?")
        from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D  # noqa: F401
        out["imports"] = "ok"
        import subprocess, stat
        bindir = pathlib.Path(kwave.__file__).parent / "bin"
        out["bin_dir"] = str(bindir)
        out["binaries"] = sorted(
            f"{p.name} ({p.stat().st_size // 1024} KB)"
            for p in bindir.rglob("*") if p.is_file()) if bindir.exists() else []
        # Why does the solver exit 127?  Resolve its dynamic dependencies and
        # try to execute it, capturing stderr.
        for name in ("kspaceFirstOrder-OMP", "kspaceFirstOrder-CUDA"):
            b = next(bindir.rglob(name), None)
            if b is None:
                continue
            b.chmod(b.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            ldd = subprocess.run(["ldd", str(b)], capture_output=True, text=True)
            out[f"{name}_ldd_missing"] = [l.strip() for l in
                                          (ldd.stdout + ldd.stderr).splitlines()
                                          if "not found" in l]
            run = subprocess.run([str(b), "--version"], capture_output=True, text=True)
            out[f"{name}_rc"] = run.returncode
            out[f"{name}_out"] = (run.stdout + run.stderr).strip()[-600:]
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


@app.function(image=kwave_image, gpu="A10G", cpu=2.0, timeout=1800)
def probe_kwave_gpu() -> dict:
    """On a GPU host: driver version (nvidia-smi) and whether the CUDA solver
    binary accepts it.  The CUDA binary of k-wave-python 0.6.2 demands a
    CUDA 13.0 driver, which the CPU probe cannot tell us about."""
    import subprocess, stat
    import kwave
    out = {"backend": "k-wave-python", "where": "gpu"}
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True)
    out["nvidia_smi"] = (smi.stdout + smi.stderr).strip()
    b = next((pathlib.Path(kwave.__file__).parent / "bin").rglob("kspaceFirstOrder-CUDA"))
    b.chmod(b.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    run = subprocess.run([str(b), "--version"], capture_output=True, text=True)
    out["cuda_rc"] = run.returncode
    out["cuda_out"] = (run.stdout + run.stderr).strip()[-700:]
    return out


@app.function(image=jwave_image, cpu=2.0, timeout=1800)
def probe_jwave() -> dict:
    out = {"backend": "jwave"}
    try:
        import jax, jax.numpy as jnp
        out["jax"] = jax.__version__
        import jwave
        out["version"] = getattr(jwave, "__version__", "?")
        from jwave.acoustics import simulate_wave_propagation  # noqa: F401
        out["imports"] = "ok"
        out["smoke"] = float(jnp.sin(jnp.ones(4)).sum())
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


@app.function(image=kwave_image, cpu=4.0, timeout=3600)
def demo_kwave(nx: int = 128, ny: int = 128) -> dict:
    """A minimal 2-D k-Wave run on CPU: proves the binary runs end to end."""
    import numpy as np
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder2D import kspaceFirstOrder2D
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions

    dx = 0.1e-3
    kgrid = kWaveGrid(Vector([nx, ny]), Vector([dx, dx]))
    medium = kWaveMedium(sound_speed=1540.0, density=1000.0,
                         alpha_coeff=0.5, alpha_power=1.5)
    kgrid.makeTime(medium.sound_speed)
    p0 = np.zeros((nx, ny)); p0[nx // 2, ny // 2] = 1.0
    source = kSource(); source.p0 = p0
    sensor = kSensor()
    mask = np.zeros((nx, ny), dtype=bool); mask[2, :] = True
    sensor.mask = mask
    t0 = time.perf_counter()
    data = kspaceFirstOrder2D(
        kgrid=kgrid, medium=medium, source=source, sensor=sensor,
        simulation_options=SimulationOptions(save_to_disk=True, pml_inside=False),
        execution_options=SimulationExecutionOptions(is_gpu_simulation=False))
    wall = time.perf_counter() - t0
    p = np.asarray(data["p"] if isinstance(data, dict) else data)
    return dict(backend="k-wave-python", grid=[nx, ny], nt=int(kgrid.Nt),
                wall_s=round(wall, 2), rf_shape=list(p.shape),
                rf_absmax=float(np.abs(p).max()))


# --------------------------------------------------------------------------- #
#  Stage 1: one transmit event on a GPU
# --------------------------------------------------------------------------- #

@app.function(image=kwave_image, gpu="A10G", cpu=4.0, memory=24576,
              timeout=3600, retries=1)
def render_frame(job: dict) -> dict:
    """job: scene (dict), tissue_seed, tissue (bool), pts (P,3) mm or None,
    radius, spheres [(x,y,z,r), ...] (calibration targets), tag."""
    import numpy as np
    sys.path.insert(0, "/root")
    import wavesim as w

    sc = w.scene_from_dict(job["scene"])
    t_all = time.perf_counter()
    if job.get("tissue", True):
        c, rho = w.tissue_fields(sc, int(job["tissue_seed"]))
    else:
        c = np.full(sc.shape, sc.c0, dtype=np.float32)
        rho = np.full(sc.shape, sc.rho0, dtype=np.float32)
    n_vox = 0
    for (x, y, z, r) in job.get("spheres", []):
        n_vox += w.paint_needle(c, rho, [[x, y, z], [x, y, z]], r, sc)
    if job.get("pts") is not None:
        n_vox += w.paint_needle(c, rho, np.asarray(job["pts"]), float(job["radius"]), sc)
    ap = w.array_points(sc)
    rf, dt, t0, info = w.run_kwave(sc, c, rho, ap, gpu=True)
    info.update(n_vox=n_vox, wall_total_s=time.perf_counter() - t_all)
    return dict(tag=job["tag"], rf=rf.astype(np.float32), dt=dt, t0=t0, info=info)


@app.function(image=kwave_image, cpu=2.0, memory=8192, timeout=3600, retries=1)
def beamform_job(job: dict) -> dict:
    """Envelopes for a batch of RF records: job = scene, rf (N, Nt, n_elem),
    dt, t0, noise_sigma, seeds (N; a seed < 0 means no noise), tag.
    Returns env (N, ny, nx) float32 -- before TGC and gain, which are cheap
    and applied locally.  Beamforming is ~3 s per frame and the local
    entrypoint must not be busy that long (Modal stops the app when its
    heartbeat is starved), so it runs here."""
    import numpy as np
    sys.path.insert(0, "/root")
    import wavesim as w
    sc = w.scene_from_dict(job["scene"])
    rf = np.asarray(job["rf"], dtype=np.float32)
    envs = []
    for r, seed in zip(rf, job["seeds"]):
        if seed >= 0:
            r = w.add_noise(r, float(job["noise_sigma"]), int(seed))
        envs.append(w.beamform(r, float(job["dt"]), float(job["t0"]), sc).astype(np.float32))
    return dict(tag=job["tag"], env=np.stack(envs))


# --------------------------------------------------------------------------- #
#  Stage 0 / 2: kinematics and tracking, in the torch image
# --------------------------------------------------------------------------- #

@app.function(image=torch_image, cpu=2.0, timeout=1800)
def kinematics(regime: str, seed: int, n_frames: int, probe_kw: dict) -> dict:
    """The simulator's ground truth AND its synthetic frames, on the k-Wave
    probe geometry, as numpy.  The same call `fanout.run_one` makes, so the
    k-Wave frames and the tracker's kinematics agree by construction."""
    import numpy as np
    sys.path.insert(0, "/root")
    import torch
    torch.set_default_dtype(torch.float64)
    from gr24_needle import simulate as sim, ultrasound as us
    seq = sim.make_sequence(regime, n_frames=n_frames, seed=seed,
                            probe=us.Probe(**probe_kw))

    def f(t, dt=np.float64):
        return t.detach().cpu().numpy().astype(dt)
    meta = {k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in seq.meta.items()}
    return dict(regime=regime, seed=seed,
                centrelines=f(seq.centrelines), tip_gt=f(seq.tip_gt),
                dir_gt=f(seq.dir_gt), vis_gt=f(seq.vis_gt),
                tip_vis_gt=f(seq.tip_vis_gt), times=f(seq.times),
                frames=f(seq.frames, np.float32),
                pre_frames=f(seq.pre_frames, np.float32), meta=meta)


@app.function(image=torch_image, cpu=1.0, timeout=3600, retries=1)
def track_job(job: dict) -> dict:
    sys.path.insert(0, "/root")
    from fanout import run_one
    try:
        return run_one(**job)
    except Exception as exc:                 # a dead arm must not kill the sweep
        return dict(error=f"{type(exc).__name__}: {exc}",
                    **{k: v for k, v in job.items() if k != "external"},
                    tag=job.get("external", {}).get("tag"))


# --------------------------------------------------------------------------- #
#  Local post-processing
# --------------------------------------------------------------------------- #

def _small_scene(w):
    """A reduced scene for the GPU smoke test: 16 elements, 10 mm deep."""
    return w.KScene(nx=96, ny=128, nz=72, n_elem=16, img_width=4.5,
                    img_depth=10.0, img_nx=24, img_ny=51, elev_focus=8.0)


def _calib_scene(w, small):
    sc = _small_scene(w) if small else w.KScene()
    # weak, non-reverberating point targets
    sc.scatter_std, sc.n_fascia, sc.n_blobs = 0.0, 0, 0
    sc.c_needle, sc.rho_needle = sc.c0 * 1.1, sc.rho0 * 1.5
    return sc


def _peak_stats(env, sc, w, y_min=2.0):
    """Peak position and Gaussian-equivalent widths (sigma = FWHM / 2.355) of
    the brightest spot in an envelope image."""
    import numpy as np
    X, Y = sc.image_grid()
    env = np.where(Y >= y_min, env, 0.0)
    i, j = np.unravel_index(int(env.argmax()), env.shape)
    pk = float(env[i, j])
    half = pk / 2
    row, col = env[i, :], env[:, j]

    def fwhm(prof, step):
        above = np.flatnonzero(prof >= half)
        return float((above.max() - above.min() + 1) * step)
    dxp = sc.img_width / (sc.img_nx - 1)
    dyp = sc.img_depth / (sc.img_ny - 1)
    return dict(x=float(X[i, j]), y=float(Y[i, j]), peak=pk,
                sigma_lat=fwhm(row, dxp) / 2.355, sigma_ax=fwhm(col, dyp) / 2.355)


def run_diagnostics():
    """Background-only renders of the small scene under variations of the
    numerics (PML size, distance of the array from the PML, source mode),
    to find where the near-field clutter comes from.  Saves raw RF."""
    import numpy as np
    sys.path.insert(0, str(HERE))
    import wavesim as w
    base = dict(nx=96, ny=128, nz=72, n_elem=16, img_width=4.5, img_depth=10.0,
                img_nx=24, img_ny=51, elev_focus=8.0,
                scatter_std=0.0, n_fascia=0, n_blobs=0)
    variants = {
        "base": {},
        "pml20": dict(pml=20, nx=116, ny=148, nz=92, iy_face=22),
        "wide": dict(nx=160, nz=128),          # array far from the x/z PML
        "deepface": dict(iy_face=30, ny=146),  # 2 mm of water behind the face
        "dirichlet": dict(p_mode="dirichlet"),
        "nolens": dict(elev_focus=1e9),
        "cfl015": dict(cfl=0.15),
    }
    jobs = [dict(scene=w.scene_dict(w.KScene(**{**base, **ov})), tissue=False,
                 tissue_seed=0, pts=None, radius=0.15, spheres=[], tag=name)
            for name, ov in variants.items()]
    out = {}
    for r in render_frame.map(jobs):
        out[r["tag"]] = r
        print(f"  {r['tag']:10s} Nt {r['info']['Nt']}  solver {r['info']['wall_solver_s']:.0f} s"
              f"  rf absmax {np.abs(r['rf']).max():.3g}", flush=True)
    dest = RESULTS / "exp15_kwave_diag.npz"
    np.savez_compressed(dest, **{f"rf_{k}": v["rf"] for k, v in out.items()},
                        **{f"dt_{k}": v["dt"] for k, v in out.items()},
                        **{f"t0_{k}": v["t0"] for k, v in out.items()},
                        scenes=json.dumps({k: w.scene_dict(w.KScene(**{**base, **ov}))
                                           for k, ov in variants.items()}))
    print("->", dest)


def run_calibration(small: bool):
    import numpy as np
    sys.path.insert(0, str(HERE))
    import wavesim as w
    sc = _calib_scene(w, small)
    r = 0.15
    if small:
        targets = [(0, 5, 0), (0, 5, 0.5), (0, 5, 1.0), (0, 5, 1.5), (1.5, 3, 0)]
    else:
        targets = [(0, 12, 0), (0, 12, 0.5), (0, 12, 1.0), (0, 12, 1.5),
                   (0, 12, 2.0), (-8, 6, 0), (8, 20, 0), (0, 20, 1.0)]
    jobs = [dict(scene=w.scene_dict(sc), tissue=False, tissue_seed=0, pts=None,
                 radius=r, spheres=[(x, y, z, r)], tag=[x, y, z])
            for (x, y, z) in targets]
    # A target-free render.  The finite aperture's edge waves graze along the
    # face at 2-4 us and the bottom PML returns a weak plane echo; both are
    # static and ~5x a weak point target, so for the PSF they are subtracted
    # coherently (the scene is linear in the target).  In the tracking runs
    # the same clutter sits in the pre-insertion frames instead.
    jobs.insert(0, dict(scene=w.scene_dict(sc), tissue=False, tissue_seed=0,
                        pts=None, radius=r, spheres=[], tag="bg"))
    print(f"{len(jobs)} jobs on GPU (1 background + {len(targets)} point targets), "
          f"grid {sc.shape}, {np.prod(sc.shape) / 1e6:.1f} M cells")
    rows, envs, rfs = [], [], []
    t_wall = time.perf_counter()
    outs = list(render_frame.map(jobs))
    bg = next(o for o in outs if o["tag"] == "bg")
    print(f"  background: solver {bg['info']['wall_solver_s']:.0f} s  "
          f"total {bg['info']['wall_total_s']:.0f} s  Nt {bg['info']['Nt']}")
    for out in outs:
        if out["tag"] == "bg":
            continue
        rf = out["rf"] - bg["rf"]
        env = w.beamform(rf, out["dt"], out["t0"], sc)
        envs.append(env.astype(np.float32)); rfs.append(rf)
        st = _peak_stats(env, sc, w)
        x, y, z = out["tag"]
        st.update(true=[x, y, z], err_x=st["x"] - x, err_y=st["y"] - y,
                  info=out["info"])
        rows.append(st)
        print(f"  target ({x:5.1f},{y:5.1f},{z:4.1f})  found ({st['x']:6.2f},"
              f"{st['y']:6.2f})  peak {st['peak']:.3g}  sig_lat {st['sigma_lat']:.2f}"
              f"  sig_ax {st['sigma_ax']:.2f}  solver {out['info']['wall_solver_s']:.0f} s"
              f"  Nt {out['info']['Nt']}", flush=True)
    # elevational profile: peak vs z at the same (x, y)
    xy0 = targets[0][:2]
    prof = sorted((t["true"][2], t["peak"]) for t in rows
                  if tuple(t["true"][:2]) == tuple(xy0))
    sig_elev = None
    if len(prof) >= 3:
        zs = np.array([p[0] for p in prof]); pk = np.array([p[1] for p in prof])
        ok = pk > 0
        # peak(z) = p0 exp(-z^2 / 2 s^2)  =>  -2 ln(peak/p0) = z^2 / s^2
        q = -2 * np.log(pk[ok] / pk[0])
        m = (zs[ok] ** 2)[q > 0]
        if m.size:
            sig_elev = float(np.sqrt((m * q[q > 0]).sum() / (q[q > 0] ** 2).sum()))
    res = dict(small=small, scene=w.scene_dict(sc), targets=rows,
               background_info=bg["info"],
               elev_profile=prof, sigma_elev_fit=sig_elev,
               wall_s=time.perf_counter() - t_wall,
               fit_note="sigma_elev: least-squares Gaussian through the peak "
                        "brightness at (x,y)=%s vs z" % (list(xy0),))
    dest = RESULTS / ("exp15_kwave_calib_small.json" if small else
                      "exp15_kwave_calib.json")
    dest.write_text(json.dumps(res, indent=1, default=float))
    np.savez_compressed(dest.with_suffix(".npz"), env=np.stack(envs),
                        rf=np.stack(rfs), rf_bg=bg["rf"],
                        targets=np.array(targets, float),
                        dt=rows[0]["info"]["dt"], t0=rows[0]["info"]["t0"])
    print(f"\nsigma_elev (fit) = {sig_elev}   -> {dest}")
    return res


def _variant(elev_focus: float = 0.0) -> str:
    """Suffix of every file a run with a non-default lens focus writes, so a
    focus variant never touches the standard exp15 outputs or their cache."""
    return f"_focus{elev_focus:g}" if elev_focus else ""


def _scene(w, elev_focus: float = 0.0):
    """The standard scene, or the same scene with the lens focus moved."""
    return w.KScene(elev_focus=float(elev_focus)) if elev_focus else w.KScene()


def _progress(results, variant="", **kw):
    """Progress file + Volume commit, so `--status` (and a crash) see it."""
    f = results / f"exp15_kwave{variant}_progress.json"
    cur = json.loads(f.read_text()) if f.exists() else {}
    cur.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"))
    f.write_text(json.dumps(cur, indent=1, default=float))
    if not modal.is_local():
        vol.commit()


def run_sequences(regimes, seeds, n_frames, results, gain_regime="in_plane",
                  elev_focus: float = 0.0):
    import numpy as np
    sys.path.insert(0, str(HERE))
    import wavesim as w
    sc = _scene(w, elev_focus)
    var = _variant(elev_focus)
    probe_kw = sc.probe_kwargs
    out_dir = results / f"exp15_kwave{var}"
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    _progress(results, var, stage="kinematics", regimes=regimes, seeds=seeds, frames=n_frames)

    # ---- stage 0: kinematics, torch image -------------------------------- #
    kin_jobs = [(rg, s, n_frames, probe_kw) for rg in regimes for s in seeds]
    cal_jobs = [(gain_regime, s, 1, probe_kw) for s in seeds]
    t_w = time.perf_counter()
    kins = {}
    for k in kinematics.starmap(kin_jobs + cal_jobs):
        key = (k["regime"], k["seed"], len(k["times"]))
        kins[key] = k
    print(f"kinematics: {len(kins)} sequences in {time.perf_counter() - t_w:.0f} s")

    # ---- stage 1: k-Wave frames on GPUs ---------------------------------- #
    jobs = []
    for s in seeds:
        jobs.append(dict(scene=w.scene_dict(sc), tissue=True, tissue_seed=s,
                         pts=None, radius=0.35, tag=["bg", s, -1]))
        kc = kins[(gain_regime, s, 1)]
        jobs.append(dict(scene=w.scene_dict(sc), tissue=True, tissue_seed=s,
                         pts=kc["centrelines"][0].tolist(),
                         radius=float(kc["meta"]["radius"]), tag=["cal", s, -1]))
        for rg in regimes:
            k = kins[(rg, s, n_frames)]
            for i in range(n_frames):
                jobs.append(dict(scene=w.scene_dict(sc), tissue=True,
                                 tissue_seed=s, pts=k["centrelines"][i].tolist(),
                                 radius=float(k["meta"]["radius"]),
                                 tag=[rg, s, i]))
    # Resumable: every transmit is cached under raw/ as it arrives, so a crash
    # in a later stage (or a re-run with more regimes) does not re-render.
    def cache_of(tag):
        return out_dir / "raw" / f"{tag[0]}_s{tag[1]}_f{tag[2]}.npz"

    rf = {}
    todo = []
    for j in jobs:
        f = cache_of(j["tag"])
        if f.exists():
            z = np.load(f, allow_pickle=True)
            rf[tuple(j["tag"])] = dict(tag=j["tag"], rf=z["rf"], dt=float(z["dt"]),
                                       t0=float(z["t0"]), info=json.loads(str(z["info"])))
        else:
            todo.append(j)
    print(f"{len(jobs)} k-Wave transmits: {len(rf)} cached, {len(todo)} -> GPU",
          flush=True)
    _progress(results, var, stage="render", transmits=len(jobs), cached=len(rf),
              rendered=0)
    t_w = time.perf_counter()
    solver_s = []
    # (guard: inside a container, .map over an empty list never returned)
    for n, out in enumerate(render_frame.map(todo) if todo else [], 1):
        rf[tuple(out["tag"])] = out
        np.savez_compressed(cache_of(out["tag"]), rf=out["rf"], dt=out["dt"],
                            t0=out["t0"], info=json.dumps(out["info"], default=float))
        solver_s.append(out["info"]["wall_solver_s"])
        if n % 10 == 0 or n == len(todo):
            print(f"  [{n:3d}/{len(todo)}] solver median {np.median(solver_s):.0f} s"
                  f"  elapsed {time.perf_counter() - t_w:.0f} s", flush=True)
            _progress(results, var, rendered=n, solver_median_s=float(np.median(solver_s)),
                      render_elapsed_s=time.perf_counter() - t_w)
    wall_render = time.perf_counter() - t_w

    # ---- stage 1b: beamform on CPU workers, scanner processing locally --- #
    scd = w.scene_dict(sc)
    bjobs = []
    for s in seeds:
        bg = rf[("bg", s, -1)]
        sig_n = w.noise_sigma(bg["rf"], bg["dt"], sc)
        # clean background (for the TGC), 8 noisy draws (pre-insertion frames)
        bjobs.append(dict(scene=scd, rf=np.stack([bg["rf"]] * 9), dt=bg["dt"], t0=bg["t0"],
                          noise_sigma=sig_n, seeds=[-1] + [30_000 + 8 * s + j for j in range(8)],
                          tag=["bg", s, 0]))
        cal = rf[("cal", s, -1)]
        bjobs.append(dict(scene=scd, rf=cal["rf"][None], dt=cal["dt"], t0=cal["t0"],
                          noise_sigma=sig_n, seeds=[20_000 + s], tag=["cal", s, 0]))
        for rg in regimes:
            for i0 in range(0, n_frames, 10):
                idx = list(range(i0, min(i0 + 10, n_frames)))
                bjobs.append(dict(scene=scd, rf=np.stack([rf[(rg, s, i)]["rf"] for i in idx]),
                                  dt=bg["dt"], t0=bg["t0"], noise_sigma=sig_n,
                                  # (not hash(): str hashing is salted per interpreter)
                                  seeds=[40_000 + 1000 * s + 100 * regimes.index(rg) + i
                                         for i in idx],
                                  tag=[rg, s, i0]))
    print(f"{len(bjobs)} beamforming batches -> CPU", flush=True)
    _progress(results, var, stage="beamform", batches=len(bjobs))
    t_w = time.perf_counter()
    envs = {tuple(o["tag"]): o["env"] for o in beamform_job.map(bjobs)}
    print(f"  beamformed in {time.perf_counter() - t_w:.0f} s", flush=True)

    seqs = {}
    for s in seeds:
        bg = rf[("bg", s, -1)]
        sig_n = w.noise_sigma(bg["rf"], bg["dt"], sc)
        e_bg = envs[("bg", s, 0)]
        tgc = w.tgc_curve(e_bg[0])
        env_cal = envs[("cal", s, 0)][0] * tgc[:, None]
        kc = kins[(gain_regime, s, 1)]
        target = w.model_shaft_peak(float(kc["meta"]["incl_deg"]), float(kc["meta"]["amp"]))
        measured = w.shaft_brightness(env_cal, kc["centrelines"][0], sc)
        gain = target / measured
        pre = np.clip(e_bg[1:] * tgc[None, :, None] * gain, 0, 1).astype(np.float32)
        print(f"seed {s}: noise sigma {sig_n:.3g}, shaft brightness {measured:.3g}"
              f" -> target {target:.3f}, gain {gain:.3g}", flush=True)
        for rg in regimes:
            k = kins[(rg, s, n_frames)]
            env = np.concatenate([envs[(rg, s, i0)] for i0 in range(0, n_frames, 10)])
            frames = np.clip(env * tgc[None, :, None] * gain, 0, 1).astype(np.float32)
            np.savez_compressed(
                out_dir / f"{rg}_s{s}.npz", frames=frames, pre_frames=pre,
                synthetic=k["frames"], synthetic_pre=k["pre_frames"],
                centrelines=k["centrelines"], tip_gt=k["tip_gt"],
                dir_gt=k["dir_gt"], vis_gt=k["vis_gt"], tip_vis_gt=k["tip_vis_gt"],
                times=k["times"], tgc=tgc, gain=gain, noise_sigma=sig_n,
                meta=json.dumps(k["meta"]), scene=json.dumps(scd))
            seqs[(rg, s)] = dict(frames=frames, pre_frames=pre,
                                 synthetic=k["frames"], synthetic_pre=k["pre_frames"])
            # the model's own visibility vs what k-Wave rendered, per frame
            vis_meas = [w.shaft_brightness(frames[i], k["centrelines"][i], sc)
                        for i in range(n_frames)]
            seqs[(rg, s)]["shaft_brightness"] = vis_meas
    _progress(results, var, stage="sequences written", wall_render_s=wall_render)
    return seqs, kins, dict(wall_render_s=wall_render, solver_s=solver_s,
                            n_transmits=len(jobs))


def run_tracking(seqs, regimes, seeds, n_frames, methods, iters, probe_kw):
    import numpy as np
    jobs = []
    for (rg, s), d in seqs.items():
        for src, fr, pf in (("kwave", d["frames"], d["pre_frames"]),
                            ("synthetic", d["synthetic"], d["synthetic_pre"])):
            for m in methods:
                jobs.append(dict(regime=rg, seed=s, method=m, n_frames=n_frames,
                                 iters=iters,
                                 external=dict(frames=fr, pre_frames=pf,
                                               probe=probe_kw, tag=src)))
    print(f"{len(jobs)} tracks -> CPU", flush=True)
    rows = []
    t_w = time.perf_counter()
    for n, row in enumerate(track_job.map(jobs), 1):
        rows.append(row)
        tag = row.get("error", f"{row['tip_med']:.2f} mm")
        print(f"  [{n:3d}/{len(jobs)}] {row['regime']:9s} seed{row['seed']:<2d} "
              f"{row['tag']:9s} {row['method']:9s} {tag}", flush=True)
    return rows, time.perf_counter() - t_w


def summarise_tracks(rows):
    import statistics as S
    out = {}
    for r in rows:
        if "error" in r:
            continue
        key = f"{r['regime']}/{r['tag']}/{r['method']}"
        out.setdefault(key, []).append(r)
    summ = {}
    for key, rs in out.items():
        summ[key] = {m: S.median(float(r[m]) for r in rs
                                if r.get(m) is not None and not math.isnan(float(r[m])))
                     if any(r.get(m) is not None and not math.isnan(float(r[m])) for r in rs)
                     else None
                     for m in ("tip_med", "tip_p90", "tip_max", "axial_med",
                               "trans_med", "elev_med", "oop_med", "n_oop")}
        summ[key]["n_seeds"] = len(rs)
    return summ


@app.function(image=kwave_image, cpu=2.0, memory=16384, timeout=86400,
              volumes={str(VOL): vol})
def pipeline(regimes: list, seeds: list, frames: int, methods: list, iters: int,
             track: bool, elev_focus: float = 0.0) -> dict:
    """The whole --sequence run, orchestrated from a Modal container so that
    it does not need the launching machine.  Fan-out stays on the workers
    (render_frame on GPUs, beamform_job / track_job on CPUs); this container
    only holds the RF (~0.7 GB for 300 transmits) and writes the Volume."""
    sys.path.insert(0, "/root")
    import wavesim as w
    results = VOL / "results"
    results.mkdir(parents=True, exist_ok=True)
    sc = _scene(w, elev_focus)
    var = _variant(elev_focus)
    t_all = time.perf_counter()
    seqs, kins, render_info = run_sequences(regimes, seeds, frames, results,
                                            elev_focus=elev_focus)
    payload = dict(config=dict(regimes=regimes, seeds=seeds, frames=frames,
                               methods=methods, iters=iters, scene=w.scene_dict(sc)),
                   render=render_info,
                   shaft_brightness={f"{rg}/s{s}": d["shaft_brightness"]
                                     for (rg, s), d in seqs.items()},
                   vis_gt={f"{rg}/s{s}": kins[(rg, s, frames)]["vis_gt"].tolist()
                           for (rg, s) in seqs})
    if track:
        _progress(results, var, stage="tracking")
        rows, wall = run_tracking(seqs, regimes, seeds, frames, methods, iters,
                                  sc.probe_kwargs)
        payload.update(rows=rows, summary=summarise_tracks(rows), wall_track_s=wall)
    dest = results / f"exp15_kwave{var}_tracks.json"
    dest.write_text(json.dumps(payload, indent=1, default=float))
    _progress(results, var, stage="done", wall_total_s=time.perf_counter() - t_all)
    print(f"\n-> {dest} (on the Volume; `modal run modal_wavesim.py --fetch`)")
    return dict(wall_total_s=time.perf_counter() - t_all, summary=payload.get("summary"))


def fetch_results(include_raw: bool = True):
    """Mirror the Volume's results/ into the local results/ (same-size files
    are skipped, so this is incremental)."""
    from modal.volume import FileEntryType
    n_new = n_skip = 0
    for e in vol.listdir("results", recursive=True):
        if e.type != FileEntryType.FILE:
            continue
        rel = e.path.lstrip("/")
        if not include_raw and "/raw/" in rel:
            continue
        dest = HERE.parent / rel
        if dest.exists() and dest.stat().st_size == e.size:
            n_skip += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in vol.read_file(rel):
                f.write(chunk)
        n_new += 1
        print(f"  {rel}  {e.size / 1e6:.1f} MB")
    print(f"fetched {n_new} files, {n_skip} already current -> {RESULTS}")


def push_raw():
    """Upload the local transmit cache so the pipeline does not re-render it."""
    src = RESULTS / "exp15_kwave" / "raw"
    files = sorted(src.glob("*.npz")) if src.exists() else []
    if not files:
        print("no local raw/ cache to push")
        return
    with vol.batch_upload(force=True) as batch:
        for f in files:
            batch.put_file(str(f), f"results/exp15_kwave/raw/{f.name}")
    print(f"pushed {len(files)} cached transmits to the Volume")


def print_status(variant=""):
    try:
        txt = b"".join(vol.read_file(
            f"results/exp15_kwave{variant}_progress.json")).decode()
    except Exception as exc:                       # no run yet
        print(f"no progress file on the Volume ({type(exc).__name__})")
        return
    print(txt)
    call_f = RESULTS / f"exp15_kwave{variant}_call.txt"
    if call_f.exists():
        call_id = call_f.read_text().strip()
        try:
            r = modal.FunctionCall.from_id(call_id).get(timeout=0)
            print(f"call {call_id}: finished, wall {r['wall_total_s'] / 3600:.2f} h")
        except TimeoutError:
            print(f"call {call_id}: still running")
        except Exception as exc:
            print(f"call {call_id}: {type(exc).__name__}: {str(exc)[:500]}")


@app.local_entrypoint()
def main(probe: bool = False, demo: str = "", nx: int = 128,
         backends: str = "kwave", calib: bool = False, small: bool = False,
         diag: bool = False,
         sequence: str = "", seeds: int = 1, frames: int = 50,
         methods: str = "detector,geometry,gated", iters: int = 50,
         no_track: bool = False, wait: bool = False,
         status: bool = False, fetch: bool = False, no_raw: bool = False,
         push_raw_cache: bool = False, elev_focus: float = 0.0):
    results = []
    fns = {"kwave": probe_kwave, "kwave_gpu": probe_kwave_gpu, "jwave": probe_jwave}
    if probe:
        for fn in [fns[b] for b in backends.split(",") if b in fns]:
            r = fn.remote()
            results.append(r)
            print(json.dumps(r, indent=1)[:3000])
    if demo == "kwave":
        r = demo_kwave.remote(nx=nx, ny=nx)
        results.append(r)
        print(json.dumps(r, indent=1))
    if results:
        dest = RESULTS / "exp14_wavesim_probe.json"
        dest.write_text(json.dumps(results, indent=1))
        print(f"\n-> {dest}")

    if diag:
        run_diagnostics()
        return
    if calib:
        run_calibration(small)

    if status:
        print_status(_variant(elev_focus))
    if push_raw_cache:
        push_raw()

    if sequence:
        regimes = [r for r in sequence.split(",") if r]
        seed_list = list(range(1, seeds + 1))
        mt = [m for m in methods.split(",") if m]
        if not wait and "--detach" not in sys.argv:
            raise SystemExit("--sequence spawns the pipeline on Modal and returns; "
                             "run it as `modal run --detach modal_wavesim.py ...` "
                             "(or add --wait to block until it finishes)")
        call = pipeline.spawn(regimes, seed_list, frames, mt, iters, not no_track,
                              elev_focus)
        (RESULTS / f"exp15_kwave{_variant(elev_focus)}_call.txt").write_text(
            call.object_id + "\n")
        print(f"pipeline spawned: call {call.object_id}\n"
              f"  progress: modal run modal_wavesim.py --status\n"
              f"  logs:     modal app logs gr24-needle-wavesim\n"
              f"  results:  modal run modal_wavesim.py --fetch", flush=True)
        if wait:
            r = call.get()
            print(json.dumps(r, indent=1, default=float)[:4000])
            fetch = True

    if fetch:
        fetch_results(include_raw=not no_raw)

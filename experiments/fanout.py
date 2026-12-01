"""E12 -- the same comparison, over seeds, with error bars.

Everything in exp3/exp10/exp11 is a single clutter seed.  That is the study's
largest statistical weakness and it is pure embarrassing parallelism to fix:
every (regime, seed, method) is an independent `track()`.

Arms:
  detector   the RANSAC 2-D line detector, re-run per frame (exp3's baseline)
  geometry   the Gr(2,4) MAP tracker
  direct     IDENTICAL to `geometry` except the per-frame covariance is written
             down from F1's closed form instead of routed through
             dv_to_pq -> compute_derived -> condition_on_time: the second
             evaluation of the time slice (F16).
  fused      `geometry` plus the detector's endpoint as an axial observation
  gated      `fused`, but the endpoint is de-weighted by the model's own
             PREDICTED tip visibility (F3).  The detector reports the end of the
             bright run, which is the tip only while the tip is in the slab; the
             10-seed sweep shows `fused` losing to plain `geometry` on exactly
             the regimes where the tip is out of plane most (exit_cv 22/50,
             dropout 31/50 frames), which is what this is meant to repair.

Run locally:   PYTHONPATH=..:../../grassmann-gr24 ../.venv/bin/python fanout.py --seeds 3
On Modal:      see modal_fanout.py, which imports run_one from here.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics as S
import time

# NOTE: torch is imported inside run_one, not at module scope.  `modal_fanout.py`
# imports build_jobs/summarise from this module in the LOCAL interpreter to
# construct the job list, and that interpreter need not have torch installed.
REGIMES = ("in_plane", "oblique", "exit_cv", "dropout", "steep", "bevel")
METHODS = ("detector", "geometry", "direct", "fused", "gated")
MIRROR = (1.0, 1.0, -1.0)


def run_one(regime: str, seed: int, method: str, *, n_frames: int = 50,
            iters: int = 50, n_seg: int = 20, roi_mm: float = 6.0,
            sig_endpoint: float = 0.25, vis_floor: float = 0.1,
            incl: float | None = None, azim: float | None = None,
            radius: float | None = None, sigma_elev: float | None = None,
            depth_mm: float | None = None,
            external: dict | None = None,
            estimate_velocity: bool = False, vel_window: int = 8,
            vel_vis_min: float = 0.0) -> dict:
    """One independent track.  Returns plain JSON types.

    `external` (step 4, `modal_wavesim.py --sequence`) replaces the synthetic
    images with frames from an independent forward model while keeping the
    simulator's kinematics and ground truth: a dict with `frames` (T, ny, nx),
    `pre_frames` (P, ny, nx), `probe` (kwargs for `us.Probe`) and a `tag`
    that is copied into the result row.  The kinematics are regenerated from
    (regime, seed, n_frames, probe), so they match the frames exactly as long
    as the caller built them the same way -- which `kinematics()` in
    `modal_wavesim.py` guarantees by calling this same `make_sequence`.

    The five optional axes are the clinical sweep (3c): inclination and azimuth
    in degrees, needle radius in mm (0.35 = 22G, 0.64 = 18G), the transducer's
    elevational beam half-width, and imaging depth.  Left as None they keep the
    named regime's own values, so the 10-seed comparison and the sweep run
    through the same code path.
    """
    import torch
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)                      # workers are the parallelism
    from gr24_needle import simulate as sim, tracker as tk

    t_start = time.perf_counter()
    from gr24_needle import ultrasound as us
    ov = {k: v for k, v in (("incl", incl), ("azim", azim)) if v is not None}
    kw = {}
    if radius is not None:
        kw["radius"] = radius
    if sigma_elev is not None or depth_mm is not None:
        kw["probe"] = us.Probe(
            sigma_elev=0.60 if sigma_elev is None else sigma_elev,
            depth=45.0 if depth_mm is None else depth_mm)
    if external is not None:
        kw["probe"] = us.Probe(**external.get("probe", {}))
    seq = sim.make_sequence(regime, n_frames=n_frames, seed=seed,
                            overrides=ov or None, **kw)
    if external is not None:
        import numpy as np
        from dataclasses import replace
        fr = torch.as_tensor(np.asarray(external["frames"]), dtype=torch.float64)
        pf = torch.as_tensor(np.asarray(external["pre_frames"]), dtype=torch.float64)
        if fr.shape != seq.frames.shape or pf.shape[1:] != seq.frames.shape[1:]:
            raise ValueError(f"external frames {tuple(fr.shape)} / pre_frames "
                             f"{tuple(pf.shape)} do not match the sequence "
                             f"{tuple(seq.frames.shape)}")
        seq = replace(seq, frames=fr, pre_frames=pf)
    bg = seq.pre_frames.mean(0)
    L, R = float(seq.meta["length"]), float(seq.meta["radius"])

    vel_a, vel_v = None, None
    endpoints = None
    if method in ("detector", "fused", "gated"):
        det = [tk.initialise_from_frame(seq.frames[i], bg, seq.probe, L, R,
                                        z_break=0.0, azim_break_deg=0.0)
               for i in range(len(seq))]
        det_tips = torch.stack([s.tip for s in det])
        endpoints = det_tips[:, :2]

    if method == "detector":
        tips = det_tips
        times = seq.times.tolist()
        amp_est = float("nan")
    else:
        cfg = tk.TrackerConfig(
            iters=iters, n_seg=n_seg, roi_mm=roi_mm,
            amp_calibrated=float(seq.meta["amp"]),
            direct_conditioning=(method == "direct"),
            use_endpoint=method in ("fused", "gated"),
            gate_endpoint=(method == "gated"),
            sig_endpoint=sig_endpoint, vis_floor=vis_floor,
            estimate_velocity=estimate_velocity, vel_window=vel_window,
            vel_vis_min=vel_vis_min)
        r = tk.track(seq, cfg, verbose=False,
                     endpoints=endpoints if method in ("fused", "gated") else None)
        times = r["times"]
        tips = torch.stack([r["states"][i].tip_at(t) for i, t in enumerate(times)])
        amp_est = float(r["calibrated_amp"])
        vel_a = [float(s.a) for s in r["states"]]
        vel_v = [s.v_perp.tolist() for s in r["states"]]

    # ---- scoring ------------------------------------------------------- #
    # Scored modulo the reflection of F8: the forward model is exactly
    # invariant under mirroring in the imaging plane, so scoring against one
    # branch measures a coin flip rather than the estimate.  The components
    # are those of the same (nearer) branch as the 3-D error.
    tip3d, axial, trans, elev = [], [], [], []
    for i in range(len(times)):
        e3, a, tr, el = tk.tip_error_components(tips[i], seq.tip_gt[i],
                                                seq.dir_gt[i])
        tip3d.append(e3); axial.append(a); trans.append(tr); elev.append(el)

    oop = [tip3d[i] for i in range(len(times)) if bool(seq.tip_vis_gt[i] < 0.05)]

    def q(x, p):
        return float(torch.tensor(x).quantile(p)) if x else float("nan")

    return dict(
        regime=regime, seed=seed, method=method, n=len(times),
        tag=(None if external is None else external.get("tag")),
        incl=incl, azim=azim, radius=radius, sigma_elev=sigma_elev,
        depth_mm=depth_mm,
        n_oop=len(oop),
        tip_med=S.median(tip3d), tip_p90=q(tip3d, 0.9), tip_max=max(tip3d),
        axial_med=S.median(axial), trans_med=S.median(trans),
        elev_med=S.median(elev),
        oop_med=(S.median(oop) if oop else float("nan")),
        oop_p90=q(oop, 0.9),
        amp_est=amp_est, wall_s=time.perf_counter() - t_start,
        estimate_velocity=estimate_velocity, vel_a=vel_a, vel_v=vel_v,
        tip_err=tip3d, axial_err=axial, trans_err=trans, elev_err=elev,
    )


def describe(row):
    """Progress label: the grid cell if this is a sweep row, else the regime."""
    if row.get("incl") is None and row.get("azim") is None:
        return row["regime"]
    return " ".join(f"{lbl}{row[a]:g}" for a, lbl in
                    (("incl", "incl"), ("azim", "az"), ("radius", "r"),
                     ("sigma_elev", "se"), ("depth_mm", "d"))
                    if row.get(a) is not None)


def _star(job):
    try:
        return run_one(**job)
    except Exception as exc:                       # a dead arm must not kill the sweep
        return dict(error=f"{type(exc).__name__}: {exc}", **job)


def build_jobs(seeds, regimes, methods, **kw):
    return [dict(regime=r, seed=s, method=m, **kw)
            for r in regimes for s in seeds for m in methods]


def build_sweep(seeds, methods, incls, azims, radii, *, regime="in_plane",
                sigma_elevs=(None,), depths=(None,), **kw):
    """The 3c clinical sweep: a grid over the parameters a clinician asks about.

    The six named regimes are illustrative anecdotes.  This asks the question
    that decides whether the method is usable in a given procedure, and it is
    the same embarrassingly parallel shape as the seed sweep.

    All five axes `run_one` accepts are sweepable.  `sigma_elevs` and `depths`
    default to a single `None` — the probe's own values — because the grid is
    multiplicative and the first three axes already cost 300 tracks; pass a
    list to open them.
    """
    return [dict(regime=regime, seed=s, method=m, incl=i, azim=a, radius=r,
                 sigma_elev=e, depth_mm=z, **kw)
            for i in incls for a in azims for r in radii
            for e in sigma_elevs for z in depths
            for s in seeds for m in methods]


# The axes `run_one` accepts beyond (regime, seed, method).  `summarise_sweep`
# groups by whichever of these actually varied in the rows it is given.
SWEEP_AXES = ("incl", "azim", "radius", "sigma_elev", "depth_mm")
METRICS = ("tip_med", "tip_p90", "axial_med", "trans_med", "elev_med",
           "oop_med", "n_oop")


def _agg(vals):
    v = [float(x) for x in vals if x is not None and not math.isnan(float(x))]
    if not v:
        return None
    q = S.quantiles(v, n=4) if len(v) >= 4 else None
    return dict(median=S.median(v), lo=min(v), hi=max(v),
                iqr=(q[2] - q[0]) if q else None, n_seeds=len(v))


def summarise(rows):
    """Median across seeds, plus the seed-to-seed spread that exp3 cannot show."""
    out = {}
    ok = [r for r in rows if "error" not in r]
    for regime in sorted({r["regime"] for r in ok}):
        for method in sorted({r["method"] for r in ok}):
            g = [r for r in ok if r["regime"] == regime and r["method"] == method]
            if g:
                out[f"{regime}/{method}"] = {k: _agg([r[k] for r in g])
                                             for k in METRICS[:-1]}
    return out


def _fmt(v):
    return "none" if v is None else f"{v:g}"


def _cell(g, methods):
    """One grid cell: every metric, aggregated across seeds, per method."""
    return {m: {k: _agg([r[k] for r in g if r["method"] == m]) for k in METRICS}
            for m in methods}


def summarise_sweep(rows, base="detector", model="geometry"):
    """The 3c grid summary.  `summarise` is the wrong shape for a sweep.

    A sweep is pinned to one regime, so grouping by (regime, method) collapses
    every cell of the grid into a single number and throws away the only thing
    the sweep was run to find out.  This groups by the axes that actually
    varied:

      marginal      one axis at a time -- "what does azimuth alone cost me?"
      cells         the full crossing, keyed `incl=40/azim=10/radius=0.64`
      head_to_head  `base` vs `model` in each cell, as a ratio and a winner,
                    which is the comparison the study exists to make
      envelope      for each method and axis, the largest axis value whose
                    median tip error is still under a clinical tolerance

    Rows carrying an `error` key are counted and otherwise ignored, so a dead
    arm shrinks a cell instead of poisoning it.
    """
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return dict(axes=[], methods=[], n_rows=0, n_errors=len(rows))
    axes = [a for a in SWEEP_AXES if len({r.get(a) for r in ok}) > 1]
    methods = sorted({r["method"] for r in ok})
    out = dict(axes=axes, methods=methods, n_rows=len(ok),
               n_errors=len(rows) - len(ok),
               regimes=sorted({r["regime"] for r in ok}))

    out["marginal"] = {
        a: {_fmt(v): _cell([r for r in ok if r.get(a) == v], methods)
            for v in sorted({r.get(a) for r in ok}, key=lambda x: (x is None, x))}
        for a in axes}

    def key(r):
        return "/".join(f"{a}={_fmt(r.get(a))}" for a in axes)

    keys = sorted({key(r) for r in ok})
    out["cells"] = {k: _cell([r for r in ok if key(r) == k], methods)
                    for k in keys}

    h2h = {}
    for k, cell in out["cells"].items():
        b = (cell.get(base) or {}).get("tip_med")
        m = (cell.get(model) or {}).get("tip_med")
        best = [(c["tip_med"]["median"], name) for name, c in cell.items()
                if c.get("tip_med")]
        h2h[k] = dict(
            base=b["median"] if b else None,
            model=m["median"] if m else None,
            ratio=(b["median"] / m["median"]) if b and m and m["median"] else None,
            best=min(best)[1] if best else None)
    out["head_to_head"] = h2h
    won = [v for v in h2h.values() if v["ratio"] is not None]
    out["head_to_head_summary"] = dict(
        n_cells=len(won),
        n_model_better=sum(1 for v in won if v["ratio"] > 1),
        best_ratio=max((v["ratio"] for v in won), default=None),
        worst_ratio=min((v["ratio"] for v in won), default=None))

    out["envelope"] = {}
    for a in axes:
        vals = sorted({r.get(a) for r in ok}, key=lambda x: (x is None, x))
        out["envelope"][a] = {}
        for m in methods:
            per = [(v, _agg([r["tip_med"] for r in ok
                             if r.get(a) == v and r["method"] == m]))
                   for v in vals]
            out["envelope"][a][m] = {
                f"under_{tol:g}mm": next(
                    (_fmt(v) for v, g in reversed(per)
                     if g and g["median"] <= tol), None)
                for tol in (1.0, 2.0, 5.0)}
    return out


def _floats(s):
    return [float(x) for x in s.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--frames", type=int, default=50)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="")
    # 3c.  The sweep used to exist only in `modal_fanout.py`, which left the two
    # drivers not interchangeable despite that module's docstring.
    ap.add_argument("--sweep", action="store_true",
                    help="the 3c clinical grid instead of the regime list")
    ap.add_argument("--regime", default="in_plane", help="--sweep: regime to pin")
    ap.add_argument("--incls", default="10,20,30,40,52")
    ap.add_argument("--azims", default="0,2,5,10,20")
    ap.add_argument("--radii", default="0.35,0.64", help="mm; 0.35=22G, 0.64=18G")
    ap.add_argument("--sigma-elevs", default="", help="mm; blank = probe default")
    ap.add_argument("--depths", default="", help="mm; blank = probe default")
    args = ap.parse_args()

    if args.sweep:
        jobs = build_sweep(range(1, args.seeds + 1), args.methods.split(","),
                           incls=_floats(args.incls), azims=_floats(args.azims),
                           radii=_floats(args.radii), regime=args.regime,
                           sigma_elevs=_floats(args.sigma_elevs) or (None,),
                           depths=_floats(args.depths) or (None,),
                           n_frames=args.frames, iters=args.iters)
    else:
        jobs = build_jobs(range(1, args.seeds + 1), args.regimes.split(","),
                          args.methods.split(","), n_frames=args.frames,
                          iters=args.iters)
    out = args.out or ("../results/exp13_clinical_sweep.json" if args.sweep
                       else "../results/exp12_fanout.json")
    print(f"{len(jobs)} jobs on {args.procs} processes")

    t0 = time.perf_counter()
    import multiprocessing as mp
    with mp.Pool(args.procs) as pool:
        rows = []
        for i, row in enumerate(pool.imap_unordered(_star, jobs), 1):
            rows.append(row)
            tag = row.get("error", f"{row['tip_med']:.2f} mm")
            print(f"  [{i:3d}/{len(jobs)}] {describe(row):24s} "
                  f"seed{row['seed']:<3d} {row['method']:9s} {tag}", flush=True)

    # Record only the knobs that applied.  The first 3c run recorded `regimes`
    # as all six while sweeping `in_plane` alone, which reads as a six-regime
    # result it is not.
    cfg = vars(args).copy()
    cfg["out"] = out
    cfg["backend"] = "local"
    for k in ("methods", "regimes"):                 # lists, as modal_fanout writes them
        cfg[k] = cfg[k].split(",")
    for k in (("regimes",) if args.sweep else
              ("regime", "incls", "azims", "radii", "sigma_elevs", "depths")):
        cfg.pop(k, None)
    payload = dict(config=cfg, rows=rows,
                   summary=(summarise_sweep(rows) if args.sweep
                            else summarise(rows)),
                   wall_s=time.perf_counter() - t0)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\n{len(rows)} rows in {payload['wall_s']:.0f} s -> {out}")


if __name__ == "__main__":
    main()

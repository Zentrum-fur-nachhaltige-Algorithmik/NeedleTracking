"""exp16: re-estimating the velocity from the sequence of tips, on the stored
k-Wave frames of exp15.

No simulation is run.  The frames in results/exp15_kwave/ are tracked again
with `TrackerConfig.estimate_velocity` on, and compared with the stored exp15
tracks (velocity fixed at its bootstrap value).  Writes
results/exp16_velocity_kwave.json.

    python experiments/exp16_velocity_kwave.py [--workers 8] [--window 8]
"""
from __future__ import annotations

import argparse
import json
import statistics as S
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
RESULTS = HERE.parent / "results"
REGIMES = ["in_plane", "oblique", "exit_cv", "dropout", "steep", "bevel"]


def _job(job):
    from fanout import run_one
    import wavesim as w
    d = np.load(RESULTS / "exp15_kwave" / f"{job['regime']}_s{job['seed']}.npz",
                allow_pickle=True)
    ext = dict(frames=d["frames"], pre_frames=d["pre_frames"],
               probe=w.KScene().probe_kwargs, tag="kwave")
    row = run_one(job["regime"], job["seed"], job["method"], n_frames=50, iters=50,
                  external=ext, estimate_velocity=job["estimate_velocity"],
                  vel_window=job["window"], vel_vis_min=job["vis_min"])
    row["window"] = job["window"]; row["vis_min"] = job["vis_min"]
    row["speed_gt"] = float(json.loads(str(d["meta"]))["speed"])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--vis-min", type=float, default=0.0)
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--methods", default="geometry,gated")
    ap.add_argument("--frozen", action="store_true",
                    help="velocity fixed at its bootstrap value (the exp15 setting)")
    ap.add_argument("--baseline-check", action="store_true",
                    help="also re-run without velocity estimation")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    jobs = [dict(regime=r, seed=s, method=m, estimate_velocity=not args.frozen, window=args.window,
                 vis_min=args.vis_min)
            for r in REGIMES for s in seeds for m in args.methods.split(",")]
    if args.baseline_check:
        jobs += [dict(regime="in_plane", seed=1, method="geometry",
                      estimate_velocity=False, window=args.window,
                      vis_min=0.0)]
    with Pool(args.workers) as pool:
        rows = []
        for n, row in enumerate(pool.imap_unordered(_job, jobs), 1):
            rows.append(row)
            print(f"[{n:3d}/{len(jobs)}] {row['regime']:9s} s{row['seed']} "
                  f"{row['method']:9s} vel={row['estimate_velocity']} "
                  f"tip_med={row['tip_med']:.3f}", flush=True)
    dest = RESULTS / (f"exp16_velocity_kwave_w{args.window}_v{args.vis_min:g}.json"
                      if not args.frozen else "exp16_velocity_kwave_frozen.json")
    dest.write_text(json.dumps(dict(window=args.window, vis_min=args.vis_min, rows=rows), indent=1))
    print("wrote", dest)


if __name__ == "__main__":
    main()

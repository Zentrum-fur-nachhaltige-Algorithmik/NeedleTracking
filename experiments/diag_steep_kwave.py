"""Diagnose the exp15 `steep` failure (F18): geometry / gated at 12.6 / 7.2 mm
on the k-Wave frames against 0.5 mm on the model's own frames, while the
detector holds 0.95 mm on the same frames.

Hypothesis, from a numpy-only measurement on results/exp15_kwave/steep_s1.npz:
along the k-Wave shaft, brightness RISES with depth (0.12 at 0-4 mm to 0.64 at
20-24 mm, median slope +88 % per 10 mm) while the synthetic shaft is flat
(-21 %).  An along-shaft brightness gradient is exactly the cue the forward
model reads as elevation (exp7.3, F9): to the model, a shaft brighter at the
tip than at the entry is a shaft crossing the imaging plane.  A scalar
amplitude cannot absorb a gradient, so amplitude calibration is not the fix.

Four arms, per frame, same tracker code and config as exp15:

  A  k-Wave frames, as in exp15                         the failure, per frame
  B  k-Wave frames with the depth gradient divided out  should recover
  C  synthetic frames with the gradient multiplied in   should fail like A
  D  synthetic frames, as in exp15                      control

and for arm A the data NLL of the tracker's estimate against the NLL of the
ground-truth state under the same likelihood, full frame: if the ground truth
scores WORSE than the estimate, the model is wrong, not the optimiser.  If it
scores better, the optimiser (bootstrap or warm start) is what lost it.

Run:   cd experiments && PYTHONPATH=.. ../.venv/bin/python diag_steep_kwave.py
       (--iters 50 --methods geometry,gated --arms A,B,C,D; ~2 min per track)
Writes results/exp15_steep_diag.json and results/fig7_steep_diag.png.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import statistics as S
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))


def depth_gain(frames, centrelines, width, depth, deg=1):
    """Brightness along the shaft against depth, pooled over frames, fitted
    with a low-order polynomial and normalised to mean 1 over the depths the
    shaft occupies.  Returns g(y) per image row (ny,) and the fit."""
    T, ny, nx = frames.shape
    ys, bs = [], []
    for i in range(T):
        for p in centrelines[i]:
            j = int(round((p[0] + width / 2) / width * (nx - 1)))
            r = int(round(p[1] / depth * (ny - 1)))
            if 1 <= r < ny - 1 and 1 <= j < nx - 1:
                ys.append(p[1])
                bs.append(float(frames[i, r - 1:r + 2, j - 1:j + 2].max()))
    ys, bs = np.asarray(ys), np.asarray(bs)
    coef = np.polyfit(ys, bs, deg)
    y_rows = np.linspace(0.0, depth, ny)
    g = np.polyval(coef, y_rows)
    g = np.maximum(g, 0.05 * g.max())
    occupied = (y_rows >= ys.min()) & (y_rows <= ys.max())
    g = g / g[occupied].mean()
    return g, dict(coef=coef.tolist(), y_min=float(ys.min()), y_max=float(ys.max()),
                   n_samples=int(len(ys)))


RUN_STYLE = {   # colour (Okabe-Ito), line style, marker, description
    "A": ("#000000", "-", "o", "A  k-Wave"),
    "B": ("#0072B2", "--", "s", "B  k-Wave, depth gradient removed"),
    "C": ("#D55E00", "-", "^", "C  synthetic, gradient imposed"),
    "D": ("#56B4E9", "--", "v", "D  synthetic"),
    "E": ("#009E73", "-", "D", "E  k-Wave, bootstrap deferred"),
    "F": ("#CC79A7", "-", "x", "F  k-Wave, started from the truth"),
}


def plot_arms(out, methods):
    """Figure 7 from the merged JSON, at the width of a printed page.  Panels:
    tip error per frame for each method, the estimated |z| of the first method,
    and for run A the data term at the ground truth minus that at the estimate.
    Every run has its own colour, line style and marker; each track is drawn
    from the frame at which it starts.  The repetition F-roi0 coincides with F
    and is not drawn."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                             "xtick.labelsize": 8, "ytick.labelsize": 8,
                             "legend.fontsize": 8, "font.family": "DejaVu Sans"})
        fig, ax = plt.subplots(2, 2, figsize=(6.5, 5.6))
        runs = [(k, a) for k, a in out["arms"].items() if k in RUN_STYLE]

        def draw(a_, m, field):
            for key, a in runs:
                if m not in a:
                    continue
                col, ls, mk, lab = RUN_STYLE[key]
                x = np.arange(len(a[m][field])) + int(a[m].get("first_frame", 0))
                a_.plot(x, a[m][field], color=col, ls=ls, lw=1.3, marker=mk, ms=3.5,
                        markevery=(int(x[0]) % 6, 6), label=lab)
            a_.grid(True, which="major", lw=0.3, color="0.85")

        for j, m in enumerate(methods[:2]):
            draw(ax[0, j], m, "tip_err")
            ax[0, j].set(title=f"tip error, {m}", yscale="log")
            ax[0, j].set_ylim(0.02, 60)
        ax[0, 0].set_ylabel("mm")
        draw(ax[1, 0], methods[0], "z_est")
        ax[1, 0].set(title=f"estimated $|z|$ of the tip, {methods[0]}", xlabel="frame",
                     ylabel="mm")
        nll = out["arms"].get("A", {}).get(methods[0], {}).get("nll_gt_minus_est")
        if nll is not None:
            ax[1, 1].plot(nll, color=RUN_STYLE["A"][0], lw=1.3, marker="o", ms=3.5,
                          markevery=6)
            ax[1, 1].axhline(0, color="0.4", lw=0.8, ls=":")
            ax[1, 1].grid(True, lw=0.3, color="0.85")
            ax[1, 1].set(title=f"run A, {methods[0]}: data term,\ntruth minus estimate",
                         xlabel="frame", ylabel="nats")
        else:
            ax[1, 1].set_axis_off()
        h, l = ax[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, handlelength=3.2)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(RESULTS / "fig7_steep_diag.png", dpi=300)
        plt.close(fig)
    except Exception as exc:                        # the JSON is the deliverable
        print(f"(no figure: {type(exc).__name__}: {exc})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(RESULTS / "exp15_kwave" / "steep_s1.npz"))
    ap.add_argument("--regime", default="steep")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--methods", default="geometry,gated")
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--n-seg", type=int, default=20)
    ap.add_argument("--roi-mm", type=float, default=6.0)
    ap.add_argument("--suffix", default="",
                    help="appended to the arm keys in the JSON (e.g. '-roi0'), so a "
                         "variant does not overwrite the standard arm")
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw fig7 from the saved JSON without tracking")
    args = ap.parse_args()
    if args.plot_only:
        plot_arms(json.loads((RESULTS / "exp15_steep_diag.json").read_text()),
                  [m for m in args.methods.split(",") if m])
        return

    import torch
    torch.set_default_dtype(torch.float64)
    from dataclasses import replace
    from gr24_needle import simulate as sim, tracker as tk, ultrasound as us
    from gr24_needle.geometry import NeedleState

    d = np.load(args.npz)
    scene = json.loads(str(d["scene"]))
    meta = json.loads(str(d["meta"]))
    probe = us.Probe(width=scene["img_width"], depth=scene["img_depth"],
                     nx=scene["img_nx"], ny=scene["img_ny"])
    seq = sim.make_sequence(args.regime, n_frames=len(d["times"]), seed=args.seed,
                            probe=probe)
    assert np.allclose(seq.tip_gt.numpy(), d["tip_gt"], atol=1e-6), \
        "kinematics do not match the npz -- make_sequence changed?"

    kw, kw_pre = d["frames"].astype(np.float64), d["pre_frames"].astype(np.float64)
    sy, sy_pre = d["synthetic"].astype(np.float64), d["synthetic_pre"].astype(np.float64)
    g, gfit = depth_gain(kw, d["centrelines"], probe.width, probe.depth)
    print(f"depth gain over the shaft's depths {gfit['y_min']:.1f}-{gfit['y_max']:.1f} mm: "
          f"{g.min():.2f} .. {g.max():.2f} (relative), fit {gfit['coef']}")
    G = g[:, None]
    arms = {
        "A": ("kwave", kw, kw_pre),
        "B": ("kwave/flattened", kw / G, kw_pre / G),
        "C": ("synthetic*gradient", sy * G, sy_pre * G),
        "D": ("synthetic", sy, sy_pre),
    }
    # E: the GT-free fix for the bootstrap -- k-Wave frames unmodified, the
    # track started at the first frame from which three consecutive detections
    # advance like a needle being inserted: each step between half and twice
    # the nominal insertion distance per frame (meta speed / fps, 0.5 mm here).
    # The first version of this arm accepted frame 0 because the detections at
    # frames 0 and 1 AGREED to 0.2 mm -- a stable false positive passes a
    # stability test.  On this sequence the detector finds the needle at frame
    # 7 (8.8 mm jump from frame 6, then steps of 0.3-0.6 mm).
    arms["E"] = ("kwave/late-bootstrap", kw, kw_pre)
    # F: k-Wave frames with the tracker started from the ground-truth state --
    # not a fix, the upper bound: does the warm-started MAP HOLD the needle on
    # these frames when it starts on it?
    arms["F"] = ("kwave/GT-init", kw, kw_pre)
    step_nom = float(meta["speed"]) / float(meta["fps"])
    step_lo, step_hi = 0.5 * step_nom, 2.0 * step_nom
    arms = {k: v for k, v in arms.items() if k in args.arms.split(",")}
    methods = [m for m in args.methods.split(",") if m]

    def slice_seq(s, k):
        """The same sequence from frame k on (all per-frame fields)."""
        return replace(s, frames=s.frames[k:], clean=s.clean[k:], times=s.times[k:],
                       tip_gt=s.tip_gt[k:], dir_gt=s.dir_gt[k:],
                       centrelines=s.centrelines[k:], vis_gt=s.vis_gt[k:],
                       tip_vis_gt=s.tip_vis_gt[k:])

    mir = torch.tensor([1.0, 1.0, -1.0])
    L, R = float(meta["length"]), float(meta["radius"])
    amp = float(meta["amp"])
    out = dict(npz=os.path.relpath(args.npz, start=str(RESULTS.parent)), iters=args.iters, methods=methods, depth_gain=g.tolist(),
               depth_gain_fit=gfit, arms={})

    def gt_state(i):
        t = float(seq.times[i])
        return NeedleState.make(d_hat=seq.dir_gt[i], tip=seq.tip_gt[i],
                                a=float(meta["speed"]), v_perp=(0.0, 0.0, 0.0),
                                t_anchor=t, length=L, radius=R,
                                log_amp=math.log(amp))

    def full_nll(state, i, frames_t, bg):
        with torch.no_grad():
            img = us.render(state, float(seq.times[i]), probe, n_seg=args.n_seg)
            img = us.compose(img, bg)
            return float(tk._nll(img, frames_t[i], "rayleigh"))

    for key, (label, fr, pf) in arms.items():
        s = replace(seq, frames=torch.as_tensor(fr), pre_frames=torch.as_tensor(pf))
        bg = s.pre_frames.mean(0)
        det = [tk.initialise_from_frame(s.frames[i], bg, probe, L, R,
                                        z_break=0.0, azim_break_deg=0.0)
               for i in range(len(s))]
        det_tips = torch.stack([st.tip for st in det])
        endpoints = det_tips[:, :2]
        res = {}
        # the detector, per frame, for reference
        det_err = [min(float((det_tips[i] - s.tip_gt[i]).norm()),
                       float((det_tips[i] * mir - s.tip_gt[i]).norm()))
                   for i in range(len(s))]
        res["detector"] = dict(tip_err=det_err, tip_med=S.median(det_err))
        k0 = 0
        init = None
        if key == "E":
            steps = [float((det_tips[i + 1] - det_tips[i]).norm()) for i in range(len(s) - 1)]
            ok = [step_lo <= st <= step_hi for st in steps]
            k0 = next((i for i in range(len(ok) - 2) if ok[i] and ok[i + 1] and ok[i + 2]),
                      0)
            res["bootstrap_frame"] = k0
            res["detector_step_mm"] = steps
            res["step_gate_mm"] = [step_lo, step_hi]
            print(f"  E bootstrap deferred to frame {k0} (first three consecutive "
                  f"detection steps within {step_lo:.2f}-{step_hi:.2f} mm; detector "
                  f"error there {det_err[k0]:.2f} mm)")
            s = slice_seq(s, k0)
            endpoints = endpoints[k0:]
        if key == "F":
            init = gt_state(0)
        for m in methods:
            t0 = time.perf_counter()
            cfg = tk.TrackerConfig(iters=args.iters, n_seg=args.n_seg, roi_mm=args.roi_mm,
                                   amp_calibrated=amp,
                                   use_endpoint=(m in ("fused", "gated")),
                                   gate_endpoint=(m == "gated"),
                                   sig_endpoint=0.25, vis_floor=0.1)
            r = tk.track(s, cfg, verbose=False, init=init,
                         endpoints=endpoints if m in ("fused", "gated") else None)
            tip_err, z_est, elev_deg, oop, nll_est, nll_gt = [], [], [], [], [], []
            a_est, axial_err, incl_deg = [], [], []
            for i, t in enumerate(r["times"]):
                st = r["states"][i]
                est = st.tip_at(t)
                a_est.append(float(st.a))
                axial_err.append(float(((est - s.tip_gt[i]) * s.dir_gt[i]).sum()))
                # in-plane inclination of the estimate, deg from horizontal: the
                # field that drifts in arm F (52 -> 82 deg over the dim frames)
                incl_deg.append(math.degrees(math.atan2(float(st.d_hat[1]),
                                                        abs(float(st.d_hat[0])))))
                tip_err.append(min(float((est - s.tip_gt[i]).norm()),
                                   float((est * mir - s.tip_gt[i]).norm())))
                z_est.append(abs(float(est[2])))
                elev_deg.append(math.degrees(math.asin(max(-1.0, min(1.0, float(st.d_hat[2]))))))
                oop.append(float(r["reports"][i]["out_of_plane_mm"]))
                if key == "A":
                    nll_est.append(full_nll(st, i, s.frames, bg))
                    nll_gt.append(full_nll(gt_state(i), i, s.frames, bg))
            init = r["init"]
            init_err = min(float((init.tip - s.tip_gt[0]).norm()),
                           float((init.tip * mir - s.tip_gt[0]).norm()))
            res[m] = dict(tip_err=tip_err, tip_med=S.median(tip_err),
                          tip_p90=float(np.percentile(tip_err, 90)),
                          first_frame=k0, a_est=a_est, axial_err_signed=axial_err,
                          incl_deg=incl_deg,
                          roi_mm=args.roi_mm,
                          z_est=z_est, z_med=S.median(z_est),
                          elev_deg=elev_deg, elev_deg_med=S.median(elev_deg),
                          out_of_plane_mm=oop,
                          bootstrap_tip_err=init_err,
                          wall_s=time.perf_counter() - t0)
            if key == "A":
                res[m].update(nll_est=nll_est, nll_gt=nll_gt,
                              nll_gt_minus_est=[a - b for a, b in zip(nll_gt, nll_est)],
                              frames_gt_scores_worse=int(sum(a > b for a, b in zip(nll_gt, nll_est))))
            line = (f"  {key} {label:19s} {m:9s} tip med {res[m]['tip_med']:6.2f} "
                    f"p90 {res[m]['tip_p90']:6.2f}  |z| med {res[m]['z_med']:5.2f}  "
                    f"elev {res[m]['elev_deg_med']:+5.1f} deg  bootstrap {init_err:5.2f} mm")
            if key == "A":
                line += (f"  GT worse than estimate in {res[m]['frames_gt_scores_worse']}/"
                         f"{len(nll_gt)} frames (median NLL diff "
                         f"{S.median(res[m]['nll_gt_minus_est']):+.0f})")
            print(line, flush=True)
        print(f"  {key} {label:19s} detector  tip med {res['detector']['tip_med']:6.2f}")
        out["arms"][key + args.suffix] = dict(label=label + args.suffix, **res)

    dest = RESULTS / "exp15_steep_diag.json"
    if dest.exists():                       # merge: arms run separately accumulate
        try:
            prev = json.loads(dest.read_text())
            merged = dict(prev.get("arms", {}))
            merged.update(out["arms"])
            out["arms"] = {k: merged[k] for k in sorted(merged)}
        except Exception as exc:
            print(f"(could not merge the previous JSON: {type(exc).__name__}: {exc})")
    dest.write_text(json.dumps(out, indent=1, default=float))

    plot_arms(out, methods)
    print(f"-> {dest}")


if __name__ == "__main__":
    main()

"""E3 -- does it actually track, and where does the geometry earn its keep?

Baseline: the SAME 2-D line detector used to bootstrap, re-run independently on
every frame.  That is the honest stand-in for an appearance-only tracker: it
sees the image and nothing else, and it is deliberately the same detector, so
any difference is attributable to the geometry and not to a better front end.

Model: the Gr(2,4) MAP tracker (11-D state, warm-started, speckle likelihood,
constant-velocity prior).

Reported per regime: 3-D tip error, in-plane tip error, shaft direction error,
per-frame wall time, and the same errors restricted to the frames where the
needle is INVISIBLE (slab mass < 0.05), which is where the claim lives.
"""
from common import *                                                # noqa
import argparse, math, time
from gr24_needle import simulate as sim, tracker as tk, ultrasound as us

ap = argparse.ArgumentParser()
ap.add_argument("--frames", type=int, default=50)
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--n-seg", type=int, default=20)
ap.add_argument("--regimes", default="in_plane,oblique,dropout,steep,bevel")
ap.add_argument("--ablate", action="store_true")
ap.add_argument("--ablate-frames", type=int, default=30)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()

out = {"config": vars(args)}


def make_cfg(seq, **kw):
    """Amplitude comes from an offline calibration (the machine gain and the
    needle gauge are both known before the needle goes in).  exp7.3 shows why
    it cannot be estimated in-sequence."""
    return tk.TrackerConfig(iters=args.iters, n_seg=args.n_seg,
                            amp_calibrated=float(seq.meta["amp"]), **kw)


def baseline_track(seq, bg):
    """Independent 2-D detection on every frame."""
    tips, dirs, wall = [], [], []
    for i in range(len(seq)):
        t0 = time.perf_counter()
        # A 2-D detector legitimately reports z = 0 and zero azimuth: it has
        # no basis for anything else.  No symmetry break here.
        st = tk.initialise_from_frame(seq.frames[i], bg, seq.probe,
                                      float(seq.meta["length"]),
                                      float(seq.meta["radius"]),
                                      z_break=0.0, azim_break_deg=0.0)
        wall.append(time.perf_counter() - t0)
        tips.append(st.tip); dirs.append(st.d_hat)
    return torch.stack(tips), torch.stack(dirs), wall


def summarise(tips, dirs, seq, mask=None):
    e3 = (tips - seq.tip_gt).norm(dim=-1)
    e2 = (tips[:, :2] - seq.tip_gt[:, :2]).norm(dim=-1)
    cos = (dirs * seq.dir_gt).sum(-1).abs().clamp(max=1.0)
    ang = torch.rad2deg(torch.arccos(cos))
    sel = slice(None) if mask is None else mask
    def st(x):
        x = x[sel]
        if x.numel() == 0:
            return None
        return dict(mean=float(x.mean()), median=float(x.median()),
                    p90=float(x.quantile(0.9)), max=float(x.max()))
    return dict(tip3d_mm=st(e3), tip_inplane_mm=st(e2), dir_deg=st(ang),
                n=int(len(e3) if mask is None else mask.sum()))


for regime in args.regimes.split(","):
    banner(f"E3  regime = {regime}")
    seq = sim.make_sequence(regime, n_frames=args.frames, seed=args.seed)
    bg = seq.pre_frames.mean(0)
    invis = seq.vis_gt < 0.05
    tipinvis = seq.tip_vis_gt < 0.05
    print(f"  frames={len(seq)}  invisible(shaft)={int(invis.sum())}  "
          f"invisible(tip)={int(tipinvis.sum())}")

    bt, bd, bw = baseline_track(seq, bg)
    res = tk.track(seq, make_cfg(seq), verbose=True)
    mt = torch.stack([s.tip_at(t) for s, t in zip(res["states"], res["times"])])
    md = torch.stack([s.d_hat for s in res["states"]])

    row = dict(
        n_invisible_shaft=int(invis.sum()), n_invisible_tip=int(tipinvis.sum()),
        baseline_all=summarise(bt, bd, seq),
        model_all=summarise(mt, md, seq),
        baseline_tip_invisible=summarise(bt, bd, seq, tipinvis),
        model_tip_invisible=summarise(mt, md, seq, tipinvis),
        baseline_shaft_invisible=summarise(bt, bd, seq, invis),
        model_shaft_invisible=summarise(mt, md, seq, invis),
        wall_ms_model=dict(mean=1e3 * sum(res["wall"]) / len(res["wall"]),
                           max=1e3 * max(res["wall"])),
        wall_ms_baseline=dict(mean=1e3 * sum(bw) / len(bw)),
        per_frame=dict(t=res["times"], tip_err=res["tip_err"],
                       dir_err=res["dir_err_deg"],
                       vis_pred=[r["slab_mass"] for r in res["reports"]],
                       vis_gt=seq.vis_gt.tolist(),
                       tip_vis_gt=seq.tip_vis_gt.tolist(),
                       oop_mm=[r["out_of_plane_mm"] for r in res["reports"]],
                       baseline_tip_err=(bt - seq.tip_gt).norm(dim=-1).tolist()),
    )
    print(f"\n  {'':22s} {'all frames':>22s} {'tip out of plane':>22s}")
    for who in ("baseline", "model"):
        a = row[f"{who}_all"]["tip3d_mm"]; b = row[f"{who}_tip_invisible"]["tip3d_mm"]
        bs = "     n/a (no such frames)" if b is None else \
             f"{b['median']:8.2f} / {b['p90']:8.2f}"
        print(f"  {who+' tip3d med/p90':22s} {a['median']:8.2f} / {a['p90']:8.2f}"
              f"     {bs}")
    a = row["baseline_all"]["dir_deg"]; m = row["model_all"]["dir_deg"]
    print(f"  {'direction med (deg)':22s} baseline {a['median']:6.2f}   "
          f"model {m['median']:6.2f}")
    print(f"  wall/frame: model {row['wall_ms_model']['mean']:.0f} ms, "
          f"baseline {row['wall_ms_baseline']['mean']:.0f} ms")
    out[regime] = row

if args.ablate:
    banner("E3  ablations on 'oblique'")
    seq = sim.make_sequence("oblique", n_frames=args.ablate_frames,
                            seed=args.seed)
    abl = {}
    for name, kw in (("rayleigh + bg + calibrated amp", dict()),
                     ("l2 instead of rayleigh", dict(likelihood="l2")),
                     ("amplitude from bootstrap fit", dict(amp=None)),
                     ("amplitude left free", dict(amp=None, free_amp=True)),
                     ("no background model", dict())):
        kw = dict(kw)
        drop_amp = kw.pop("amp", "keep") is None
        c = (tk.TrackerConfig(iters=args.iters, n_seg=args.n_seg, **kw)
             if drop_amp else make_cfg(seq, **kw))
        r = tk.track(seq, c, use_background=("no background" not in name),
                     verbose=False)
        mt = torch.stack([s.tip_at(t) for s, t in zip(r["states"], r["times"])])
        md = torch.stack([s.d_hat for s in r["states"]])
        abl[name] = summarise(mt, md, seq)
        print(f"  {name:32s} tip3d med {abl[name]['tip3d_mm']['median']:6.2f} mm  "
              f"p90 {abl[name]['tip3d_mm']['p90']:6.2f}  "
              f"dir med {abl[name]['dir_deg']['median']:5.2f} deg")
    out["ablations"] = abl

save("exp3_tracking", out)

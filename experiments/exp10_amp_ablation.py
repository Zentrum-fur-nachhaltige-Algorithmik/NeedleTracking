"""E10 -- the amplitude ablation, run where the degeneracy is actually live.

The exp3 ablation runs on `oblique`, whose 4.5 deg azimuth gives the shaft a
brightness gradient along its length -- which is exactly condition (b) of exp7.3
for BREAKING the amplitude / out-of-plane degeneracy.  So it shows no penalty
for leaving the amplitude free, and it cannot: the degeneracy is not present in
that regime.

This re-runs the ablation on the two regimes whose shaft is PARALLEL to the
imaging plane (azimuth 0), where exp7.3 says the degeneracy is exact.
"""
from common import *                                                # noqa
import math
from gr24_needle import simulate as sim, tracker as tk

N, ITERS, NSEG = 25, 50, 20
out = {}
banner("E10  amplitude free vs calibrated, at azimuth 0 (degeneracy live)")
print(f"  {'regime':>10} {'amplitude':>26} {'tip3d med':>11} {'p90':>8} "
      f"{'dir med':>9} {'amp est':>9}")
rows = []
for regime in ("in_plane", "exit_cv"):
    seq = sim.make_sequence(regime, n_frames=N, seed=1)
    for label, kw in (("calibrated (offline)",
                       dict(amp_calibrated=float(seq.meta["amp"]))),
                      ("fitted once at bootstrap", dict()),
                      ("left free every frame", dict(free_amp=True))):
        cfg = tk.TrackerConfig(iters=ITERS, n_seg=NSEG, **kw)
        r = tk.track(seq, cfg, verbose=False)
        mt = torch.stack([s.tip_at(t) for s, t in zip(r["states"], r["times"])])
        md = torch.stack([s.d_hat for s in r["states"]])
        M = torch.tensor([1., 1., -1.], dtype=mt.dtype)
        e = torch.minimum((mt - seq.tip_gt).norm(dim=-1),
                          (mt * M - seq.tip_gt).norm(dim=-1))
        cs = torch.maximum((md * seq.dir_gt).sum(-1).abs(),
                           (md * M * seq.dir_gt).sum(-1).abs()).clamp(max=1.0)
        ang = torch.rad2deg(torch.arccos(cs))
        rows.append(dict(regime=regime, amplitude=label,
                         med=float(e.median()), p90=float(e.quantile(0.9)),
                         dir=float(ang.median()), amp=r["calibrated_amp"]))
        print(f"  {regime:>10} {label:>26} {float(e.median()):11.2f} "
              f"{float(e.quantile(0.9)):8.2f} {float(ang.median()):9.2f} "
              f"{r['calibrated_amp']:9.2f}")
out["rows"] = rows
print("\n  True amplitude is 0.92 in every row.  `exit_cv` starts 0.9 mm out of")
print("  plane, so a bootstrap fit there charges the missing visibility to the")
print("  gain; `in_plane` starts in the slice and the fit is sound.  This is the")
print("  operational rule that follows from exp7.3: calibrate the amplitude")
print("  offline, or bootstrap only on a frame where the shaft is in the plane.")
save("exp10_amp_ablation", out)

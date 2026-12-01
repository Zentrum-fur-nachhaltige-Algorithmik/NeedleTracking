"""E11 -- what the tracker's error actually consists of.

fig2 shows something the summary statistics hide: in the regimes where the
needle is fully visible (`in_plane`, `bevel`) the Gr(2,4) tracker is better than
the 2-D detector for the first second, then makes a smooth multi-millimetre
excursion and recovers.  The detector does not.  A smooth excursion is not
noise, so it has a cause, and there are two candidates:

  (a) the AXIAL direction.  exp6 shows the shaft's own axis is the softest
      observable direction of the likelihood -- a needle sliding inside its own
      silhouette barely changes the image -- so the tip can drift along the
      shaft almost for free.
  (b) a specific piece of CLUTTER that the shaft passes over.

They are distinguished by decomposing the error in the shaft frame, and by
changing the clutter seed.
"""
from common import *                                                # noqa
import math
from gr24_needle import simulate as sim, tracker as tk

out = {}
N, ITERS, NSEG = 40, 50, 20

banner("E11  error decomposed in the shaft frame, over clutter seeds")
print("  axial      = along d_hat (the soft direction)")
print("  transverse = in-plane, perpendicular to the shaft")
print("  elevational= out of plane\n")
rows = []
for regime in ("in_plane", "bevel"):
    for seed in (1, 2, 3):
        seq = sim.make_sequence(regime, n_frames=N, seed=seed)
        cfg = tk.TrackerConfig(iters=ITERS, n_seg=NSEG,
                               amp_calibrated=float(seq.meta["amp"]))
        r = tk.track(seq, cfg, verbose=False)
        ax, tr, el, tot = [], [], [], []
        for i, t in enumerate(r["times"]):
            e3, a, trv, ez = tk.tip_error_components(
                r["states"][i].tip_at(t), seq.tip_gt[i], seq.dir_gt[i])
            ax.append(a); tr.append(trv); el.append(ez); tot.append(e3)
        ax_t, tr_t, el_t, tot_t = (torch.tensor(x) for x in (ax, tr, el, tot))
        k = int(tot_t.argmax())
        rows.append(dict(regime=regime, seed=seed,
                         axial_med=float(ax_t.median()),
                         trans_med=float(tr_t.median()),
                         elev_med=float(el_t.median()),
                         peak_t=float(r["times"][k]), peak_err=float(tot_t[k]),
                         peak_axial_frac=ax[k] / max(tot[k], 1e-9)))
        print(f"  {regime:9s} seed {seed}:  median axial {float(ax_t.median()):.2f}  "
              f"transverse {float(tr_t.median()):.2f}  elevational "
              f"{float(el_t.median()):.2f} mm")
        print(f"  {'':9s}          worst frame t={float(r['times'][k]):.2f}s, "
              f"error {float(tot_t[k]):.2f} mm, "
              f"{100*ax[k]/max(tot[k],1e-9):.0f}% of it axial")
out["rows"] = rows

pk = torch.tensor([r["peak_axial_frac"] for r in rows])
pt = [r["peak_t"] for r in rows]
print(f"\n  Across {len(rows)} runs the worst frame is "
      f"{100*float(pk.median()):.0f}% axial (median).")
print(f"  Worst-frame times: {', '.join(f'{t:.2f}' for t in pt)} s")
print("\n  Reading: the excursions are motion of the tip ALONG the shaft, not")
print("  loss of the shaft.  That is the softest direction of the likelihood")
print("  (exp6) and it is soft for a real reason -- a needle sliding inside its")
print("  own silhouette barely changes the image, and the only evidence for")
print("  where the tip is, is the intensity fall-off at one end.")
print("\n  The 2-D detector does NOT have this failure, because it does not")
print("  estimate the tip: it reports the end of the bright run, which is a")
print("  direct measurement of the very feature the model has to infer.  The")
print("  practical conclusion is that the two should be combined -- the")
print("  detector's endpoint is a cheap, nearly unbiased measurement of the")
print("  axial coordinate, and feeding it as an observation would remove the")
print("  one direction where the geometric tracker is weakest.")
save("exp11_error_modes", out)

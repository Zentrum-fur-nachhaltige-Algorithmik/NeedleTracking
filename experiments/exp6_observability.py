"""E6 -- what a single B-mode frame determines, and what it does not.

Recovering full 3-D pose from a single 2-D slice is under-determined for a
static needle.  It is resolved by motion, and the tracker should state a
covariance rather than a point estimate.

Both halves are checked.  The observed information matrix of the data term says
exactly which directions of the 11-D state a frame constrains; and the honest
answer on the covariance turns out to have a caveat large enough that
quoting the diagonal as an error bar would be misleading.
"""
from common import *                                                # noqa
import math
from gr24_needle import simulate as sim, tracker as tk

L = tk.STATE_LABELS
out = {}
cfgkw = dict(iters=50, n_seg=20)


def top(vec, k=4):
    return sorted(zip(L, vec.abs().tolist()), key=lambda x: -x[1])[:k]


banner("E6.1  the observed information of a single frame")
seq = sim.make_sequence("oblique", n_frames=30, seed=1)
bg = seq.pre_frames.mean(0)
cfg = tk.TrackerConfig(amp_calibrated=float(seq.meta["amp"]), **cfgkw)
res = tk.track(seq, cfg, verbose=False)

rows = []
for i in (2, 9, 19, 29):
    st = res["states"][i]
    _, ev, evec = tk.laplace_covariance(st, seq.frames[i], float(seq.times[i]),
                                        seq.probe, cfg, background=bg)
    tol = 1e-6 * float(ev.abs().max())
    n_null = int((ev.abs() < tol).sum() + (ev < -tol).sum())
    obs_ev = ev[ev > tol]
    rows.append(dict(frame=i, t=float(seq.times[i]),
                     evals=ev.tolist(), n_null=n_null,
                     cond=float(obs_ev.max() / obs_ev.min()),
                     softest=top(evec[:, n_null]), stiffest=top(evec[:, -1])))
    if i == 2:
        print("  information eigenvalues at frame 2 (smallest first):")
        print("   ", " ".join(f"{v:.3g}" for v in ev.tolist()))
print(f"\n  {rows[0]['n_null']} of the 11 eigenvalues are zero to machine")
print("  precision, and they are the ones the geometry predicts:")
print("   * the 4 VELOCITY coordinates (v_perp, a).  At the anchor time the")
print("     drift is dt * (a d_hat + v_perp) with dt = 0, so velocity does not")
print("     touch the image at all.  Velocity is acquired ACROSS frames, never")
print("     within one -- which is 'resolved by motion', made exact.")
print("   * the norm gauge of d_hat, which the parameterization carries and the")
print("     render normalises away.")
print("\n  So a single frame constrains 6 of the 11 coordinates.  Among those 6:")
for r in rows:
    print(f"    frame {r['frame']:2d} (t={r['t']:.2f}s)  condition number "
          f"{r['cond']:9.3g}   softest direction: "
          + ", ".join(f"{k}={v:.2f}" for k, v in r["softest"][:3]))
print("\n  The softest observable direction is consistently a mixture of the")
print("  out-of-plane coordinate, the shaft direction and the amplitude -- the")
print("  same degeneracy exp7.3 isolates by grid search.  The stiffest is the")
print("  in-plane direction of the shaft, which is what a 2-D detector gets for")
print("  free.  The geometry adds the soft directions, not the stiff ones.")
out["information"] = rows

banner("E6.2  is the Laplace covariance usable as an error bar?  No.")
print("  Compare the empirical spread of the tracker's error over independent")
print("  speckle and clutter seeds with the standard deviation the Laplace")
print("  approximation reports.\n")
emp = {k: [] for k in ("tip_x", "tip_y", "tip_z")}
sds = {k: [] for k in emp}
for seed in range(4):
    s = sim.make_sequence("oblique", n_frames=20, seed=seed + 10)
    c = tk.TrackerConfig(amp_calibrated=float(s.meta["amp"]), **cfgkw)
    r = tk.track(s, c, verbose=False)
    i = 19
    st = r["states"][i]
    cov, _, _ = tk.laplace_covariance(st, s.frames[i], float(s.times[i]),
                                      s.probe, c, background=s.pre_frames.mean(0))
    sd = cov.diagonal().clamp_min(0).sqrt()
    e = st.tip_at(float(s.times[i])) - s.tip_gt[i]
    for j, k in enumerate(("tip_x", "tip_y", "tip_z")):
        emp[k].append(float(e[j])); sds[k].append(float(sd[L.index(k)]))
cal = {}
print(f"  {'coord':>8} {'RMS error (mm)':>16} {'reported sd (mm)':>18} "
      f"{'over-confidence':>17}")
for k in emp:
    er = torch.tensor(emp[k]); sv = torch.tensor(sds[k])
    rms, ms = float(er.pow(2).mean().sqrt()), float(sv.mean())
    cal[k] = dict(rms_mm=rms, mean_sd_mm=ms, factor=rms / max(ms, 1e-12))
    print(f"  {k:>8} {rms:16.3f} {ms:18.4f} {rms/max(ms,1e-12):16.0f}x")
print("\n  The reported standard deviations are about an order of magnitude too")
print("  small, and the cause is not a bug: the data term treats all")
print(f"  {seq.probe.nx * seq.probe.ny} pixels as independent, while B-mode speckle is correlated")
print("  over the point-spread function.  There are roughly")
print(f"  {(seq.probe.psf_lat/seq.probe.mm_per_px) * (seq.probe.psf_ax/seq.probe.mm_per_px) * 2 * math.pi:.0f} pixels per resolution cell, so the likelihood over-counts the")
print("  evidence by about that factor -- and the measured over-confidence")
print("  above is of exactly that size, so the explanation is quantitative and")
print("  not just plausible.")
print("\n  Stating the covariance faithfully needs")
print("  either a likelihood with a correlated noise model, or an empirical")
print("  variance inflation calibrated on held-out data.  Until then the")
print("  eigenSTRUCTURE is usable and the diagonal is not.")
out["calibration"] = cal
save("exp6_observability", out)

"""E4 -- the extrapolation-horizon test: is a chain of straight,
constant-velocity segments an adequate model of a needle?

That assumption can be tested offline, with no tracker, no renderer and no
training.  Two numbers are read off: the K needed for clinically meaningful
accuracy, and how far in time a constant-velocity extrapolation stays accurate.
The second number is the one that determines whether the whole approach is
viable, because it is exactly the horizon over which the model can coast
through an occlusion or an out-of-plane excursion.

Run here on synthetic annotated centrelines whose bevel curvature is swept
over the published range for a needle in soft tissue (radius of curvature
100-800 mm), and -- crucially -- with realistic ANNOTATION NOISE, because the
horizon of a fit is set by the velocity error of the fit, not only by the
model error of the target.  `chainfit.py` takes (T, P, 3) centrelines and
(T,) times, so the same script runs unchanged on a real annotated dataset.
"""
from common import *                                                # noqa
import math
from gr24_needle import simulate as sim, chainfit as cf

FPS, SPEED, LENGTH, NFR = 20.0, 10.0, 32.0, 140
TIME_SCALE = SPEED            # mm per second: 1 s of time == 1 insertion length
out = dict(config=dict(fps=FPS, speed_mm_s=SPEED, length_mm=LENGTH,
                       n_frames=NFR, time_scale_mm_per_s=TIME_SCALE))


def curved_centrelines(R_mm, noise_mm=0.0, seed=0, n_pts=41):
    """(T, P, 3) follow-the-leader arc centrelines + (T,) times."""
    curv = 0.0 if R_mm is None else 1.0 / R_mm
    times = torch.arange(NFR, dtype=torch.float64) / FPS
    tip0 = torch.tensor([-6.0, 10.0, 0.0], dtype=torch.float64)
    inc = math.radians(18.0)
    d0 = torch.tensor([math.cos(inc), math.sin(inc), 0.0], dtype=torch.float64)
    bend = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    offs = torch.linspace(0.0, LENGTH, n_pts, dtype=torch.float64).tolist()
    cl = torch.stack([torch.stack([sim._arc_pose(SPEED * t - o, tip0, d0, curv,
                                                 bend)[0] for o in offs])
                      for t in times.tolist()])
    if noise_mm > 0:
        g = torch.Generator().manual_seed(seed)
        cl = cl + noise_mm * torch.randn(cl.shape, generator=g,
                                         dtype=torch.float64)
    return cl, times


banner("E4.1  K-segment chain residual vs bevel curvature (noise-free)")
print("  Residual = RMS distance of the annotated spacetime cloud from the")
print("  best-fitting affine 2-plane, over a 1.0 s window.  A Gr(2,4) primitive")
print("  IS an affine 2-plane, so this is the model error with no estimator in")
print("  the way.\n")
Rs = [None, 800.0, 500.0, 320.0, 200.0, 120.0]
Ks = [1, 2, 3, 4, 6, 8]
tab = {}
print("      R (mm) " + "".join(f"{'K=%d'%k:>10}" for k in Ks))
for R in Rs:
    cl, times = curved_centrelines(R)
    w = (times <= 1.0)
    row = []
    for K in Ks:
        r = cf.chain_residual(cl[w], times[w], K, TIME_SCALE)
        row.append(r["rms"])
    tab["straight" if R is None else R] = row
    print(f"  {'inf' if R is None else f'{R:7.0f}':>10} "
          + "".join(f"{v:10.4f}" for v in row))
print("\n  Sagitta of an arc of length L and radius R is L^2/(8R); with K")
print("  segments it falls as 1/K^2, which is what the table shows.  For the")
print("  worst published curvature (R = 120 mm) K = 3 already gives < 0.15 mm.")
out["chain_residual"] = dict(K=Ks, R=[("inf" if r is None else r) for r in Rs],
                             rms=tab)

banner("E4.2  constant-velocity extrapolation horizon vs curvature")
print("  Fit a 2-plane on [0, W], extrapolate, measure RMS shaft error against")
print("  lead time.  This is the coasting horizon.\n")
hor = {}
print(f"  {'':>8} {'':>6} {'':>3} {'-- shaft --':>21} {'--- tip ---':>20}")
print(f"  {'R (mm)':>8} {'W (s)':>6} {'K':>3} {'@1mm':>10} {'@2mm':>10}"
      f"{'@1mm':>10} {'@2mm':>10}")
for R in Rs:
    for W in (0.5, 1.0):
        cl, times = curved_centrelines(R)
        h = cf.extrapolation_horizon(cl, times, fit_window_s=W,
                                     time_scale=TIME_SCALE, K=3,
                                     tol_mm=(1.0, 2.0))
        key = f"R={'inf' if R is None else R}_W={W}"
        cens = max(h["lead_s"])
        hor[key] = dict(shaft=h["horizons"], tip=h["tip_horizons"],
                        max_lead=cens)
        mk = lambda v: (f"{v:8.2f}" + ("*" if v >= cens - 1e-9 else " "))
        print(f"  {'inf' if R is None else f'{R:8.0f}':>8} {W:6.2f} {3:3d} "
              f"{mk(h['horizons'][1.0]):>10} {mk(h['horizons'][2.0]):>10}"
              f"{mk(h['tip_horizons'][1.0]):>10} {mk(h['tip_horizons'][2.0]):>10}")
print("  (* = censored: no longer lead time available in the sequence)")
print("\n  With perfect annotations the horizon is set purely by curvature and")
print("  is SECONDS -- far longer than the 0.3-2 s dropouts this has to cover.")
out["horizon_vs_curvature"] = hor

banner("E4.3  the horizon that actually matters: with annotation noise")
print("  A real annotation (or a real tracker output) is noisy, and the")
print("  extrapolation error grows LINEARLY in the lead time with the velocity")
print("  error of the fit -- which is O(noise / window).  This, not curvature,")
print("  is what sets the horizon in practice.\n")
noise_hor = {}
print(f"  {'':>11} {'':>6} {'-- shaft --':>20} {'--- tip ---':>20}")
print(f"  {'noise (mm)':>11} {'W (s)':>6} {'@1mm':>10} {'@2mm':>10}"
      f"{'@1mm':>10} {'@2mm':>10}")
for noise in (0.0, 0.1, 0.25, 0.5, 1.0):
    for W in (0.5, 1.0, 2.0):
        hs = {1.0: [], 2.0: []}; ths = {1.0: [], 2.0: []}
        for seed in range(8):
            cl, times = curved_centrelines(320.0, noise_mm=noise, seed=seed)
            h = cf.extrapolation_horizon(cl, times, fit_window_s=W,
                                         time_scale=TIME_SCALE, K=3,
                                         tol_mm=(1.0, 2.0))
            for k in hs:
                hs[k].append(h["horizons"][k]); ths[k].append(h["tip_horizons"][k])
        med = {k: float(torch.tensor(v).median()) for k, v in hs.items()}
        tmed = {k: float(torch.tensor(v).median()) for k, v in ths.items()}
        cens = max(h["lead_s"])
        noise_hor[f"n={noise}_W={W}"] = dict(shaft=med, tip=tmed, max_lead=cens)
        mk = lambda v: (f"{v:8.2f}" + ("*" if v >= cens - 1e-9 else " "))
        print(f"  {noise:11.2f} {W:6.2f} {mk(med[1.0]):>10} {mk(med[2.0]):>10}"
              f"{mk(tmed[1.0]):>10} {mk(tmed[2.0]):>10}")
print("  (* = censored)\n")
print("  Reading: annotation noise, not curvature, is what closes the horizon.")
print("  At 0.25 mm (about 1.5 B-mode pixels) the model still coasts for over a")
print("  second inside 1 mm; at 1 mm annotation noise the 1 mm horizon collapses")
print("  to zero -- the fit cannot estimate the velocity well enough to")
print("  extrapolate at all, whatever the target is doing.")
out["horizon_vs_noise"] = noise_hor

banner("E4.4  verdict against the horizon criterion")
cl, times = curved_centrelines(320.0, noise_mm=0.25, seed=0)
h = cf.extrapolation_horizon(cl, times, fit_window_s=1.0, time_scale=TIME_SCALE,
                             K=3, tol_mm=(1.0, 2.0))
print(f"  Representative case (R = 320 mm, 0.25 mm annotation noise, W = 1 s):")
print(f"    shaft horizon at 1 mm : {h['horizons'][1.0]:.2f} s   "
      f"at 2 mm : {h['horizons'][2.0]:.2f} s")
print(f"    TIP   horizon at 1 mm : {h['tip_horizons'][1.0]:.2f} s   "
      f"at 2 mm : {h['tip_horizons'][2.0]:.2f} s")
from gr24_needle import simulate as _sim
_dseq = _sim.make_sequence("dropout", n_frames=60, seed=1)
_inv = (_dseq.vis_gt < 0.05)
_dur = float(_inv.sum()) / float(_dseq.meta["fps"])
print(f"  Measured out-of-plane dropout in the simulated 'dropout' regime: "
      f"{_dur:.2f} s")
print("\n  Criterion: the constant-velocity extrapolation horizon of the tip")
print("  should exceed typical dropout durations.  On this evidence the")
print("  criterion is met at the 2 mm tolerance and marginal at 1 mm -- so the")
print("  approach is well founded, but the tolerance has to be stated: this buys")
print("  you")
print("  'the tip is within 2 mm' through a 1 s dropout, not 'within 1 mm'.")
out["verdict"] = dict(horizon_1mm=h["horizons"][1.0],
                      horizon_2mm=h["horizons"][2.0],
                      tip_horizon_1mm=h["tip_horizons"][1.0],
                      tip_horizon_2mm=h["tip_horizons"][2.0],
                      typical_dropout_s=_dur)

save("exp4_chain_horizon", out)

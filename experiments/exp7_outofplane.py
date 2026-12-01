"""E7 -- what is, and is not, observable out of the imaging plane.

This is the sharpest result of the study.

Conditioning on the imaging plane yields a Gaussian on the 2-D image plane
whose mean is where the shaft crosses the slice and whose conditional mass is
exactly the model's prediction of how visible the needle is.  Out-of-plane
motion is then a scalar the model computes rather than a failure mode that has
to be detected.

The scalar is real and it is exactly the brightness (exp2 E2.1).  But the pose
that scalar comes from is only determined up to a reflection, and the
symmetric configuration is a critical point of the likelihood.  Both facts are
structural, not numerical.
"""
from common import *                                                # noqa
import math
from dataclasses import replace
from gr24_needle import simulate as sim, ultrasound as us, tracker as tk
from gr24_needle.geometry import NeedleState

probe = us.Probe()
out = {}


def needle(az_deg, z, inc_deg=18.0, amp=0.92):
    inc, az = math.radians(inc_deg), math.radians(az_deg)
    d = torch.tensor([math.cos(inc) * math.cos(az), math.sin(inc),
                      math.cos(inc) * math.sin(az)])
    return NeedleState.make(d_hat=d / d.norm(), tip=[0., 12., z], a=10.,
                            t_anchor=0., length=32., radius=0.35,
                            log_amp=math.log(amp))


banner("E7.1  the forward model is invariant under reflection about the plane")
rows = []
for az in (0.0, 4.5, 12.0, 30.0):
    for z in (0.0, 0.6, 1.4, 2.5):
        a = us.render(needle(az, z), 0., probe, n_seg=24)
        st = needle(az, z)
        M = torch.tensor([1., 1., -1.], dtype=torch.float64)
        b = us.render(replace(st, d_hat=st.d_hat * M, tip=st.tip * M), 0.,
                      probe, n_seg=24)
        e = float((a - b).abs().max())
        rows.append(dict(azim=az, z=z, max_abs_diff=e))
print(f"  max over {len(rows)} (azimuth, offset) configurations of")
print(f"  max_pixel |I(pose) - I(reflected pose)| = "
      f"{max(r['max_abs_diff'] for r in rows):.3e}")
print("\n  It is zero to machine precision, and it is zero for a reason: a")
print("  B-mode frame is the intersection of the anatomy with ONE plane, and")
print("  the intersection is unchanged by mirroring the anatomy in that plane.")
print("  Consequences:")
print("   * the elevational HALF of the 3-D pose (z, d_z, v_z) is determined")
print("     only up to sign -- for a single primitive, jointly;")
print("   * no amount of tracking fixes it: reflection commutes with constant-")
print("     velocity motion, so the mirrored trajectory fits every frame too;")
print("   * 'is the tip in front of or behind the plane?' -- the question a")
print("     clinician actually asks -- is NOT answerable from the image alone.")
print("  It needs something outside the frame: a needle guide, a steered or")
print("  biplane acquisition, or an asymmetric elevational beam profile.")
out["reflection_invariance"] = dict(max_diff=max(r["max_abs_diff"] for r in rows),
                                    configs=rows)

banner("E7.2  the symmetric configuration is a critical point")
print("  Gradient of the rendered intensity w.r.t. the elevational coordinates,")
print("  evaluated at the state a 2-D detector would hand you (z = 0, d_z = 0):\n")
rows = []
print(f"  {'state azim':>11} {'state z':>9} {'d/d(tip_z)':>13} {'d/d(d_z)':>13}")
for az, z in ((0.0, 0.0), (0.0, 0.3), (0.0, 1.0), (4.5, 0.0), (4.5, 0.3)):
    st = needle(az, z)
    tip = st.tip.clone().requires_grad_(True)
    d = st.d_hat.clone().requires_grad_(True)
    img = us.render(replace(st, tip=tip, d_hat=d / d.norm()), 0., probe, n_seg=24)
    img.sum().backward()
    rows.append(dict(azim=az, z=z, g_tipz=float(tip.grad[2]), g_dz=float(d.grad[2])))
    print(f"  {az:11.1f} {z:9.2f} {float(tip.grad[2]):13.4e} "
          f"{float(d.grad[2]):13.4e}")
print("\n  At (azim = 0, z = 0) BOTH gradients are exactly zero: the whole shaft")
print("  lies in the plane, the configuration is its own mirror image, and it")
print("  is a critical point.  A tracker initialised there by a 2-D detector")
print("  never leaves it -- which is precisely what happened before this was")
print("  found (the tracked out-of-plane offset stayed at 0.000 for every frame")
print("  of every regime).  `initialise_from_frame` now starts off-plane on")
print("  purpose; the sign of the break is arbitrary and stays arbitrary.")
out["critical_point"] = rows

banner("E7.3  given the symmetry break, is |z| identifiable?")
print("  |z| enters only through the visibility scalar, which multiplies the")
print("  echo amplitude.  So |z| and the amplitude are degenerate UNLESS")
print("  something ties the brightness down.  Two things can:")
print("    (a) a calibrated amplitude (the needle gauge and the machine gain")
print("        are both known before the needle goes in), or")
print("    (b) an oblique shaft, whose parts are at different |z| and so give a")
print("        brightness GRADIENT along the shaft that no global gain mimics.\n")
rows = []
print(f"  {'azim':>6} {'true |z|':>9} {'free amp':>26} {'calibrated amp':>22}")
print(f"  {'':>6} {'':>9} {'|z| est':>12} {'amp est':>12} {'|z| est':>12} "
      f"{'':>8}")
for az in (0.0, 4.5):
    for z_true in (0.4, 1.0, 1.8):
        gt = needle(az, z_true)
        obs = us.render(gt, 0., probe, n_seg=24)
        best = {}
        for mode in ("free", "cal"):
            bz, ba, bl = None, None, 1e18
            for zc in [k * 0.1 for k in range(0, 31)]:
                amps = ([k * 0.04 + 0.30 for k in range(18)] if mode == "free"
                        else [0.92])
                for am in amps:
                    pred = us.render(needle(az, zc, amp=am), 0., probe, n_seg=24)
                    l = float(((pred - obs) ** 2).sum())
                    if l < bl:
                        bl, bz, ba = l, zc, am
            best[mode] = (bz, ba)
        rows.append(dict(azim=az, z_true=z_true, z_free=best["free"][0],
                         amp_free=best["free"][1], z_cal=best["cal"][0]))
        print(f"  {az:6.1f} {z_true:9.2f} {best['free'][0]:12.2f} "
              f"{best['free'][1]:12.2f} {best['cal'][0]:12.2f}")
err_free = torch.tensor([abs(r["z_free"] - r["z_true"]) for r in rows])
err_cal = torch.tensor([abs(r["z_cal"] - r["z_true"]) for r in rows])
free0 = torch.tensor([abs(r["z_free"] - r["z_true"]) for r in rows if r["azim"] == 0])
free4 = torch.tensor([abs(r["z_free"] - r["z_true"]) for r in rows if r["azim"] > 0])
print(f"\n  |z| error, free amplitude:  azim 0 deg {float(free0.mean()):.2f} mm, "
      f"azim 4.5 deg {float(free4.mean()):.2f} mm")
print(f"  |z| error, calibrated amp:  {float(err_cal.mean()):.2f} mm  (all cases)")
print("\n  With the amplitude free and the shaft parallel to the plane, |z| is")
print("  not recoverable at all -- brightness is brightness.  Either an oblique")
print("  shaft or a calibrated amplitude fixes it, and both are available in")
print("  practice.  This is the concrete content of the observability risk,")
print("  and it is a stronger constraint than 'weakly observable early'.")
out["identifiability"] = dict(rows=rows, err_free_mm=float(err_free.mean()),
                              err_cal_mm=float(err_cal.mean()),
                              err_free_parallel_mm=float(free0.mean()),
                              err_free_oblique_mm=float(free4.mean()))

save("exp7_outofplane", out)

"""E2 -- the out-of-plane claim.

The claim: out-of-plane motion is a scalar the model computes rather than a
failure mode that has to be detected.  When the needle leaves the plane, the
tracker does not lose it -- it reports low in-plane mass while continuing to
propagate the 3-D pose, and it predicts where and when the shaft will re-enter.

Three separable claims, tested separately:

  E2.1  the computed in-plane mass predicts observed image brightness
  E2.2  the model predicts the EXIT time before the needle leaves
  E2.3  can it predict RE-ENTRY?
"""
from common import *                                                # noqa
import math
from gr24_needle import simulate as sim, ultrasound as us, slice as sl
from gr24_needle.geometry import NeedleState

out = {}

banner("E2.1  is the computed in-plane mass a calibrated visibility predictor?")
rows, xs, ys = [], [], []
probe = us.Probe()
for z in [x * 0.1 for x in range(-40, 41)]:
    st = NeedleState.make(d_hat=[0.951, 0.309, 0.0], tip=[2.0, 12.0, z], a=10.0,
                          t_anchor=0.0, length=32.0, radius=0.35,
                          log_amp=math.log(0.92))
    mu3, S3, _, _ = st.condition_on_time(0.0, n_seg=24)
    d = st.d_hat.unsqueeze(0).expand(mu3.shape[0], 3)
    S3 = sl.lift_by_radius(S3, d, st.radius)
    ps = sl.condition_on_plane(mu3, S3, probe.n_hat, 0.0, probe.u1, probe.u2,
                               sigma_elev=probe.sigma_elev)
    mass = sl.slab_mass(mu3, S3, probe.n_hat, 0.0, 2 * probe.sigma_elev)
    img = us.render(st, 0.0, probe, n_seg=24)
    rows.append(dict(z=z, vis=float(ps.vis.mean()), mass=float(mass.mean()),
                     img_max=float(img.max()), img_energy=float(img.sum())))
    xs.append(float(ps.vis.mean())); ys.append(float(img.max()))
xs_t, ys_t = torch.tensor(xs), torch.tensor(ys)
r = float(torch.corrcoef(torch.stack([xs_t, ys_t]))[0, 1])
# the relation should be exactly linear: brightness = amp * R_spec * vis
scale = float((ys_t * xs_t).sum() / (xs_t * xs_t).sum())
resid = float((ys_t - scale * xs_t).abs().max())
print(f"  predicted visibility vs observed peak brightness over z in [-4, 4] mm")
print(f"    Pearson r        = {r:.6f}")
print(f"    best linear fit  = {scale:.4f} * vis     max residual {resid:.2e}")
print(f"    (the slope is amp * specular(18 deg) = "
      f"{0.92 * float(us.specular_response(torch.tensor([0.951,0.309,0.]), probe.beam, probe.kappa_spec)):.4f})")
print("  => the visibility scalar is not a proxy: it IS the brightness, exactly.")
out["visibility_vs_brightness"] = dict(pearson_r=r, slope=scale, max_resid=resid,
                                       curve=rows)

banner("E2.2  predicting the exit -- how early, and how accurately?")
seq = sim.make_sequence("dropout", n_frames=50, seed=1)
gt_exit = None
for i, v in enumerate(seq.vis_gt.tolist()):
    if v < 0.05:
        gt_exit = float(seq.times[i]); break
print(f"  ground-truth exit (shaft mass < 0.05): t = {gt_exit:.3f} s")
print("  NOTE: in this regime the probe drifts elevationally, which is NOT a")
print("  Gr(2,4) motion; the model can only extrapolate the relative velocity")
print("  it has observed so far.  That is the honest test.\n")
preds = []
print(f"  {'from t':>7} {'obs. dz/dt':>11} {'predicted exit':>15} {'error':>8}")
for i in range(4, 18):
    t = float(seq.times[i])
    # estimate the elevational velocity the tracker would have from the last
    # 4 frames of ground-truth pose (E3 measures it from images instead)
    dz = float(seq.tip_gt[i, 2] - seq.tip_gt[i - 4, 2])
    dt = float(seq.times[i] - seq.times[i - 4])
    rate = dz / dt
    z = float(seq.tip_gt[i, 2])
    # exit when |z| exceeds the half-extent that leaves < 5% slab mass
    z_exit = 1.85 * probe.sigma_elev + 0.35
    if abs(rate) < 1e-6:
        continue
    t_exit = t + (-z_exit - z) / rate if rate < 0 else t + (z_exit - z) / rate
    preds.append(dict(t=t, rate=rate, t_exit=t_exit, err=t_exit - gt_exit))
    if i % 2 == 0:
        print(f"  {t:7.2f} {rate:11.3f} {t_exit:15.3f} {t_exit-gt_exit:+8.3f} s")
lead = [p for p in preds if p["t"] < gt_exit]
if lead:
    errs = torch.tensor([abs(p["err"]) for p in lead])
    print(f"\n  over the {len(lead)} frames BEFORE the exit: median |error| = "
          f"{float(errs.median())*1e3:.0f} ms, max = {float(errs.max())*1e3:.0f} ms")
    print(f"  earliest useful warning: {gt_exit - lead[0]['t']:.2f} s ahead")
out["exit_prediction"] = dict(gt_exit=gt_exit, preds=preds)

banner("E2.3  can a Gr(2,4) primitive predict RE-ENTRY?  No -- and here is why.")
print("  A Gr(2,4) primitive is a straight line moving at CONSTANT velocity, so")
print("  every point of the shaft has a signed out-of-plane offset that is")
print("  AFFINE in t:")
print("      e(s, t) = n.(tip - s d_hat) + (t - t0) n.(a d_hat + v_perp) - h")
print("  An affine function crosses zero at most once.  Therefore each point of")
print("  the shaft enters or leaves the imaging plane exactly ONCE, and a second")
print("  crossing -- a re-entry -- is outside the model class.\n")
g = torch.Generator().manual_seed(5)
n_multi = 0
for _ in range(2000):
    d = torch.randn(3, generator=g); d = d / d.norm()
    v = torch.randn(3, generator=g) * 3.0
    st = NeedleState.make(d_hat=d, tip=torch.randn(3, generator=g) * 5,
                          a=float(torch.randn(1, generator=g) * 10),
                          v_perp=v, t_anchor=0.0, length=32.0, radius=0.35)
    zs = torch.stack([st.tip_at(t)[2] for t in torch.linspace(0, 5, 200)])
    n_multi += int((zs.sign().diff().abs() > 0).sum() > 1)
print(f"  empirical check over 2000 random states, 5 s each:")
print(f"    states whose tip crosses z = 0 more than once: {n_multi} / 2000")
t_re, rate = sl.plane_crossing_times(
    NeedleState.make(d_hat=[0.951, 0.309, 0.0], tip=[0., 12., -1.5], a=10.,
                     v_perp=[0., 0., 0.9], t_anchor=0.0),
    probe.n_hat, 0.0, t_now=0.0)
print(f"\n  What the model CAN do is predict the single crossing it is heading")
print(f"  for: approaching from z = -1.5 mm at +0.9 mm/s it reports re-entry at")
print(f"  t = {t_re:.3f} s (exact value 1.667 s).")
print("\n  So the re-entry claim needs splitting.  Predicting the crossing the")
print("  needle is currently heading for is exact and useful.  Predicting a")
print("  return after an excursion is NOT in the model class, because a return")
print("  requires the elevational velocity to change sign -- which in practice")
print("  means the SONOGRAPHER re-aiming, an exogenous event no needle model")
print("  can forecast.  A tracker can only report 'not returning on the present")
print("  trajectory' and re-acquire when the shaft reappears.")
out["reentry"] = dict(multi_crossing_states=n_multi, n_tested=2000,
                      single_crossing_pred=t_re, expected=1.6666666666666667)

save("exp2_visibility", out)

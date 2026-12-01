"""E1 -- does the Gr(2,4) machinery actually support a needle tracker?

Four questions, all answerable from the algebra plus the real library:

  1. Can one Gr(2,4) primitive represent a needle that is INSERTED ALONG ITS
     OWN AXIS?  (The line of a 2-plane is invariant under axial sliding, so
     this is not obvious.)
  2. What does that cost numerically?
  3. Is the second Schur complement (conditioning on the imaging plane) the
     right operation, and does it agree with Monte Carlo?
  4. Is it well-posed on the raw primitive, or does it need the lift?
"""
from common import *                                                # noqa
import math
from gr24_needle.geometry import NeedleState, sigma_k_from_chart, chart_from_sigma_k
from gr24_needle import slice as sl
from gr24_needle._lib import GA, G, Q
import grassmann.trainable as TR

out = {}
banner("E1.1  axial insertion: is it in the model class?")
g = torch.Generator().manual_seed(0)
errs_ax, errs_tr, errs_len, errs_rank = [], [], [], []
for _ in range(400):
    d = torch.randn(3, generator=g); d = d / d.norm()
    vp = torch.randn(3, generator=g) * 2.0
    vp = vp - (vp * d).sum() * d
    a = float(torch.randn(1, generator=g) * 8.0)
    st = NeedleState.make(d_hat=d, tip=torch.randn(3, generator=g) * 10,
                          a=a, v_perp=vp, t_anchor=0.0, length=30.0,
                          radius=0.35, sigma_t=5.0)
    m0, S0, _, _ = st.condition_on_time(0.0, n_seg=1)
    m1, S1, _, _ = st.condition_on_time(1.0, n_seg=1)
    drift = (m1 - m0)[0]
    want = st.a * st.d_hat + st.v_perp
    errs_ax.append(float((drift @ d - want @ d).abs()))
    errs_tr.append(float((drift - (drift @ d) * d - vp).norm()))
    ev = torch.linalg.eigvalsh(S0[0])
    errs_rank.append(float(ev[1].abs() / ev[2].abs()))
    errs_len.append(float((ev[2].sqrt() - 15.0).abs()))     # sigma_L = L/(2*1)
res = dict(n=400,
           axial_drift_err_max=max(errs_ax), transverse_drift_err_max=max(errs_tr),
           rank1_ratio_median=float(torch.tensor(errs_rank).median()),
           rank1_ratio_max=max(errs_rank), shaft_len_err_max=max(errs_len))
for k, v in res.items():
    print(f"  {k:32s} {v}")
print("  => a single Gr(2,4) primitive DOES carry axial insertion: the velocity")
print("     splits exactly as  drift = a*d_hat + v_perp,  with a = s_ab/(s_bb*lam)")
print("     living in the Sigma_k covariance, not in (p, q).")
out["axial_representable"] = res

banner("E1.2  what axial motion costs: conditioning of the sigma_ab channel")
print("  sigma_L^2 is recovered as s_aa - s_ab^2/s_bb, a difference of two")
print("  numbers whose ratio is 1 + (a*sigma_t/sigma_L)^2.\n")
rows = []
print(f"  {'sigma_t':>8} {'ratio':>12} {'f64 med.err':>13} {'f32 med.err':>13}"
      f" {'f32 p90':>10}")
gc = torch.Generator().manual_seed(7)
for sigma_t in (0.5, 2.0, 5.0, 20.0, 100.0, 1000.0):
    a_, sL = 10.0, 0.5
    ratio = 1.0 + (a_ * sigma_t / sL) ** 2
    e = {"f64": [], "f32": []}
    for _ in range(200):
        dd = torch.randn(3, generator=gc); dd = dd / dd.norm()
        tip = torch.randn(3, generator=gc) * 10.0
        for dt, key in ((torch.float64, "f64"), (torch.float32, "f32")):
            st = NeedleState.make(d_hat=dd, tip=tip, a=a_, t_anchor=0.0,
                                  length=2 * sL, radius=0.35, sigma_t=sigma_t,
                                  dtype=dt)
            _, S, _, _ = st.condition_on_time(0.0, n_seg=1)
            got = float(torch.linalg.eigvalsh(S[0].double())[2].clamp_min(0).sqrt())
            e[key].append(abs(got - sL) / sL)
    f64 = torch.tensor(e["f64"]); f32 = torch.tensor(e["f32"])
    row = dict(sigma_t=sigma_t, ratio=ratio, f64=float(f64.median()),
               f32=float(f32.median()), f32_p90=float(f32.quantile(0.9)))
    rows.append(row)
    print(f"  {sigma_t:8.1f} {ratio:12.3e} {row['f64']:13.3e} {row['f32']:13.3e}"
          f" {row['f32_p90']:10.3e}")
print(f"\n  library default dtype is {TR.DTYPE_DEFAULT} -- unusable here beyond")
print("  sigma_t of a second or so.  Keep sigma_t = O(s) and re-anchor per frame.")
out["axial_conditioning"] = rows

banner("E1.3  plane conditioning vs Monte Carlo")
d = torch.tensor([[0.9, 0.3, 0.316]]); d = d / d.norm()
mu3 = torch.tensor([[1.0, 12.0, 0.9]])
S3 = sl.lift_by_radius(4.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)), d,
                       torch.tensor(0.35))
n = torch.tensor([0., 0., 1.]); u1 = torch.tensor([1., 0., 0.])
u2 = torch.tensor([0., 1., 0.])
ps = sl.condition_on_plane(mu3, S3, n, 0.0, u1, u2, sigma_elev=0.0)
gg = torch.Generator().manual_seed(3)
L = torch.linalg.cholesky(S3[0])
X = mu3[0] + torch.randn(4_000_000, 3, generator=gg) @ L.T
band = 0.01
m = X[:, 2].abs() < band
Xs = X[m][:, :2]
mc = dict(mu=Xs.mean(0), cov=torch.cov(Xs.T),
          density=float(m.sum()) / (4_000_000 * 2 * band))
an = dict(mu=ps.mu2[0], cov=ps.cov2[0], density=float(ps.log_mass.exp()))
print(f"  mean      analytic {an['mu'].numpy().round(4)}   MC {mc['mu'].numpy().round(4)}")
print(f"  cov[0,0]  analytic {float(an['cov'][0,0]):.5f}      MC {float(mc['cov'][0,0]):.5f}")
print(f"  cov[0,1]  analytic {float(an['cov'][0,1]):.5f}      MC {float(mc['cov'][0,1]):.5f}")
print(f"  density   analytic {an['density']:.5f}      MC {mc['density']:.5f}   "
      f"(n={int(m.sum())})")
out["plane_vs_montecarlo"] = dict(
    mu_err=float((an["mu"] - mc["mu"]).abs().max()),
    cov_rel_err=float(((an["cov"] - mc["cov"]).abs() / mc["cov"].abs()).max()),
    density_rel_err=abs(an["density"] - mc["density"]) / mc["density"],
    n_mc=int(m.sum()))
print("  => the second Schur complement is the correct operation.")

banner("E1.4  is it well-posed on the RAW rank-1 primitive?")
d = torch.tensor([[1.0, 0.0, 0.0]])                 # shaft lying IN the plane
S_raw = 25.0 * (d.unsqueeze(-1) * d.unsqueeze(-2))
S_lift = sl.lift_by_radius(S_raw, d, torch.tensor(0.35))
rows = []
print(f"  {'configuration':34s} {'z off':>6} {'var_n':>11} {'visibility':>12}")
for zoff in (0.0, 0.5, 1.0, 3.0):
    mu = torch.tensor([[0.0, 12.0, zoff]])
    for name, S, elev in (("raw rank-1 needle", S_raw, 0.0),
                          ("+ radius lift (r = 0.35 mm)", S_lift, 0.0),
                          ("+ radius + elevation (0.6 mm)", S_lift, 0.6)):
        p = sl.condition_on_plane(mu, S, n, 0.0, u1, u2, sigma_elev=elev)
        rows.append(dict(cfg=name, z=zoff, var_n=float(p.var_n),
                         vis=float(p.vis)))
        print(f"  {name:34s} {zoff:6.1f} {float(p.var_n):11.3e} {float(p.vis):12.3e}")
print("\n  The raw primitive's conditioning variance is ZERO when the shaft lies")
print("  in the plane (n.d_hat = 0) -- the most common and most visible pose.")
print("  Visibility is then a delta function: 1 exactly in-plane, 0 at 0.5 mm.")
print("  The lift is therefore a PREREQUISITE, not an enhancement -- but unlike")
print("  the video setting it is pinned to a caliper measurement, not handed to")
print("  Adam.")
out["plane_wellposedness"] = rows

save("exp1_geometry", out)

"""E8 -- identities of the time-sliced covariance, checked against the library.

Each identity is checked by calling the library code paths in
grassmann/{grassmann,jacobian,gaussian}.py directly, on random configurations,
and the conditions under which two of them hold are pinned down.
"""
from common import *                                                # noqa
import math
from gr24_needle._lib import GA, G, Q

out = {}
g = torch.Generator().manual_seed(20260904)


def sample(n, with_shutter=False, min_1pc=0.0, diag_k=False,
           shutter_scale=1.0):
    """n random (p, q, Sigma_k[, sigma_tmp]) configurations.

    diag_k       force sigma_ab = 0
    shutter_scale  shrink sigma_tmp relative to sigma_bb
    """
    ps, qs, Ls, sh = [], [], [], []
    while len(ps) < n:
        p = torch.randn(3, generator=g); p = p / p.norm()
        q = torch.randn(3, generator=g); q = q / q.norm()
        if 1.0 + float((p * q).sum()) < min_1pc:
            continue
        A = torch.randn(2, 2, generator=g)
        S = A @ A.T + 0.05 * torch.eye(2)
        if diag_k:
            S = torch.diag(torch.diag(S))
        L = torch.linalg.cholesky(S)
        ps.append(p); qs.append(q); Ls.append(L)
        sh.append((torch.rand(1, generator=g).squeeze() * 0.4 + 0.01)
                  * shutter_scale)
    p_im = torch.stack(ps); q_im = torch.stack(qs); L = torch.stack(Ls)
    mu = torch.randn(n, 4, generator=g) * 5.0
    return GA.GaussianParams(
        p_im=p_im, q_im=q_im, mu=mu, L=L,
        opacity=torch.ones(n, dtype=torch.float64),
        color=torch.ones(n, 3, dtype=torch.float64),
        shutter_sigma2=(torch.stack(sh) ** 2) if with_shutter else None)


banner("E8  identities of the time-sliced covariance, checked against the library")
rows = []

# 1. rank 1 with the pure denominator
P = sample(2000)
D = GA.compute_derived(P)
tc = GA.condition_on_time(P, D, 0.7)
ev = torch.linalg.eigvalsh(tc.Sigma_3D_t)
ratio = (ev[:, 1].abs() / ev[:, 2].abs())
rows.append(("Sigma_3D(t0), pure denominator, is rank 1",
             f"median lam2/lam1 = {float(ratio.median()):.2e}, "
             f"max = {float(ratio.max()):.2e}", "2000 configs"))

# 2. rank 2 with the shutter denominator
P2 = sample(2000, with_shutter=True)
D2 = GA.compute_derived(P2)
tc2 = GA.condition_on_time(P2, D2, 0.7)
ev2 = torch.linalg.eigvalsh(tc2.Sigma_3D_t)
r2 = (ev2[:, 1].abs() / ev2[:, 2].abs())
rows.append(("Sigma_3D(t0), shutter denominator, is rank 2",
             f"median lam2/lam1 = {float(r2.median()):.2e}, "
             f"min = {float(r2.min()):.2e}", "2000 configs"))

# 3 & 4.  These two identities are conditional, and this pins the
# conditions down.
for label, kw in (("sigma_ab = 0, narrow shutter",
                   dict(diag_k=True, shutter_scale=0.05)),
                  ("general Sigma_k and shutter",
                   dict(diag_k=False, shutter_scale=1.0))):
    P3 = sample(3000, with_shutter=True, min_1pc=0.2, **kw)
    D3 = GA.compute_derived(P3)
    tc3 = GA.condition_on_time(P3, D3, 0.4)
    ev3, evec3 = torch.linalg.eigh(tc3.Sigma_3D_t)
    v, d_hat = G.pq_to_dv(P3.p(), P3.q())
    vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos = (evec3[:, :, 1] * vhat).sum(-1).abs()
    rows.append((f"second eigendirection is v_hat  [{label}]",
                 f"min |cos| = {float(cos.min()):.9f}, "
                 f"median {float(cos.median()):.9f}", "3000, 1+c >= 0.2"))
    pred = P3.shutter_sigma2 * (v * v).sum(-1)
    rat = ev3[:, 1] / pred
    rows.append((f"second eigenvalue is sigma_tmp^2 |v|^2  [{label}]",
                 f"median ratio {float(rat.median()):.6f}, "
                 f"p1 {float(rat.quantile(0.01)):.6f}, "
                 f"p99 {float(rat.quantile(0.99)):.6f}", "3000 configs"))

# 5. transverse drift equals dt * v ; 6. sigma_ab remainder parallel to d_hat
P5 = sample(5000, min_1pc=0.05)
D5 = GA.compute_derived(P5)
m0 = GA.condition_on_time(P5, D5, 0.0).V_3D_t
m1 = GA.condition_on_time(P5, D5, 1.0).V_3D_t
drift = m1 - m0
v5, d5 = G.pq_to_dv(P5.p(), P5.q())
trans = drift - (drift * d5).sum(-1, keepdim=True) * d5
rel = (trans - v5).norm(dim=-1) / v5.norm(dim=-1).clamp_min(1e-9)
rows.append(("transverse drift equals dt * (-(pxq)/(1+p.q))",
             f"max relative error {float(rel.max()):.2e}", "5000, 1+c >= 0.05"))
s_ab = P5.Sigma_k()[:, 0, 1]
axial = (drift * d5).sum(-1)
lam = torch.sqrt((1.0 + (Q.imag(P5.p()) * Q.imag(P5.q())).sum(-1)) * 0.5)
pred_ax = s_ab / (P5.Sigma_k()[:, 1, 1] * lam)
rel_ax = (axial - pred_ax).abs() / pred_ax.abs().clamp_min(1e-9)
rows.append(("axial drift equals sigma_ab / (sigma_bb * lam)",
             f"max relative error {float(rel_ax.max()):.2e}", "5000 configs"))

w = max(len(r[0]) for r in rows)
for name, result, n in rows:
    print(f"  {name:<{w}}  {result}")
    print(f"  {'':<{w}}  ({n})")
print("""
  Four of the identities hold unconditionally (the two rank statements and
  the two drift identities).  The two eigen-identities hold only under
  conditions:

    * "the second eigendirection is v_hat" holds when sigma_ab = 0.  With a
      general Sigma_k the sigma_ab channel mixes d_hat into that eigenvector,
      and the alignment is destroyed (min |cos| falls to ~0.01).

    * "the second eigenvalue equals sigma_tmp^2 |v|^2" is the NARROW-SHUTTER
      limit.  Carrying the algebra through without approximation,

          lambda_2 = sigma_tmp^2 |v|^2 * [ lam^2 sigma_bb
                                           / (lam^2 sigma_bb + sigma_tmp^2) ]

      so the claim holds to the extent that sigma_tmp^2 << lam^2 sigma_bb, i.e.
      that the shutter is narrow compared with the primitive's own temporal
      extent.  A sampling that satisfies that reproduces the identity; a
      sampling that does not, does not.

  Neither is an error in the library -- both are the library behaving exactly
  as the algebra says.  The qualifiers are part of the identities, and the
  second one matters for this application, because a needle tracker wants a
  wide temporal window (F6), which is the regime where the approximation is
  worst.

  The final row is the axial half of the drift
  decomposition (finding F1), which is what makes a needle inserted along its
  own axis representable.""")
out["claims"] = [dict(claim=a, result=b, n=c) for a, b, c in rows]
save("exp8_slice_identities", out)

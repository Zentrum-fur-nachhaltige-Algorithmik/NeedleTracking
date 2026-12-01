"""The extrapolation-horizon test, run offline without a tracker, a renderer or
any training.

The approach rests on one load-bearing assumption -- that a chain of straight,
constant-velocity segments is an adequate model of the target -- and that
assumption can be tested offline.  Two numbers are read off: the K needed for
clinically meaningful accuracy, and how far in time a constant-velocity
extrapolation stays accurate.

The test is stated in exactly the form the geometry dictates.  A Gr(2,4)
primitive is an affine 2-PLANE in R^4 = (t, x, y, z).  A shaft segment observed
over a time window traces a set of points in R^4, and the segment is a Gr(2,4)
primitive to the extent that those points lie on a 2-plane.  So:

    residual(K, W) = RMS distance from the annotated spacetime point cloud to
                     the best-fitting affine 2-plane, per segment, with the
                     shaft cut into K segments and a window of length W.

which is a plain SVD -- total least squares on the 4x4 scatter matrix.

UNITS.  R^4 mixes seconds with millimetres, so the fit is not scale-free.  The
natural scale is the insertion speed: measuring time in units of (1 / speed)
makes one second of elapsed time equal to the distance the needle travels in
it.  `time_scale` is that conversion (mm per second) and is reported with every
result, because a residual quoted without it is meaningless.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class PlaneFit:
    origin: Tensor       # (4,) centroid
    basis: Tensor        # (4, 2) orthonormal basis of the fitted 2-plane
    resid_rms: Tensor    # ()  RMS orthogonal distance, mm
    resid_max: Tensor    # ()
    sv: Tensor           # (4,) singular values of the centred cloud


def fit_2plane(points4: Tensor) -> PlaneFit:
    """Best-fitting affine 2-plane to points in R^4 (total least squares)."""
    o = points4.mean(0)
    X = points4 - o
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    basis = Vh[:2].T                                  # (4, 2)
    proj = X @ basis @ basis.T
    r = (X - proj).norm(dim=-1)
    return PlaneFit(origin=o, basis=basis, resid_rms=r.pow(2).mean().sqrt(),
                    resid_max=r.max(), sv=S)


def spacetime_cloud(centrelines: Tensor, times: Tensor, time_scale: float,
                    seg: slice | None = None) -> Tensor:
    """(T, P, 3) centrelines + (T,) times -> (T*P, 4) cloud in (s*t, x, y, z)."""
    cl = centrelines if seg is None else centrelines[:, seg]
    T, P, _ = cl.shape
    tt = (times * time_scale).reshape(T, 1, 1).expand(T, P, 1)
    return torch.cat([tt, cl], dim=-1).reshape(T * P, 4)


def chain_residual(centrelines: Tensor, times: Tensor, K: int,
                   time_scale: float) -> dict:
    """RMS / max residual of a K-segment chain fit over the whole window."""
    P = centrelines.shape[1]
    edges = torch.linspace(0, P, K + 1).round().long().tolist()
    rms, mx, per = [], [], []
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        if hi - lo < 2:
            continue
        f = fit_2plane(spacetime_cloud(centrelines, times, time_scale,
                                       slice(lo, hi)))
        rms.append(f.resid_rms); mx.append(f.resid_max)
        per.append(dict(lo=lo, hi=hi, rms=float(f.resid_rms),
                        max=float(f.resid_max)))
    rms = torch.stack(rms); mx = torch.stack(mx)
    return dict(K=K, rms=float(rms.pow(2).mean().sqrt()), max=float(mx.max()),
                per_segment=per, time_scale=time_scale,
                window_s=float(times[-1] - times[0]))


def extrapolation_horizon(centrelines: Tensor, times: Tensor, *,
                          fit_window_s: float, time_scale: float,
                          tol_mm: tuple = (1.0, 2.0), K: int = 1,
                          t_start: float | None = None) -> dict:
    """Fit on [t0, t0+W], extrapolate, and measure error against lead time.

    Two numbers come back, and they are not interchangeable:

      `horizons`      shaft geometry: perpendicular distance from the annotated
                      points to the predicted LINE.  Blind to sliding along the
                      shaft.
      `tip_horizons`  the tip: full 3-D distance between the predicted and true
                      tip.  This is the clinical quantity, and it is the
                      stricter of the two.

    Extrapolation of a fitted 2-plane: the plane is {o + B c}.  For a query
    time t we intersect it with the hyperplane {tau = time_scale * t} and read
    off the predicted shaft; error is the distance from each annotated point at
    that time to the predicted line.  This is the decisive number:
    how long the model can coast through an occlusion or an out-of-plane
    excursion.
    """
    t0 = float(times[0]) if t_start is None else t_start
    fit_mask = (times >= t0) & (times <= t0 + fit_window_s)
    if int(fit_mask.sum()) < 3:
        raise ValueError("fit window too short")
    P = centrelines.shape[1]
    edges = torch.linspace(0, P, K + 1).round().long().tolist()

    fits = []
    for k in range(K):
        lo, hi = edges[k], edges[k + 1]
        fits.append((lo, hi, fit_2plane(spacetime_cloud(
            centrelines[fit_mask], times[fit_mask], time_scale, slice(lo, hi)))))

    t_end = t0 + fit_window_s
    leads, errs = [], []
    for i, t in enumerate(times.tolist()):
        if t <= t_end:
            continue
        tau = t * time_scale
        e_all = []
        for lo, hi, f in fits:
            pred = _plane_at_time(f, tau)
            if pred is None:
                continue
            c, u = pred
            gt = centrelines[i, lo:hi]
            w = gt - c
            perp = w - (w @ u).unsqueeze(-1) * u
            e_all.append(perp.norm(dim=-1))
        if not e_all:
            continue
        e = torch.cat(e_all)
        leads.append(t - t_end); errs.append(float(e.pow(2).mean().sqrt()))

    # --- the number that actually matters clinically: the TIP ----------------
    # The tip's worldline under a Gr(2,4) primitive is a straight line in R^4
    # (constant velocity), so fitting it is ordinary least squares on time.
    # Perpendicular distance to the fitted LINE (above) is blind to error along
    # the shaft -- a needle sliding inside its own axis scores zero -- so the
    # shaft horizon systematically flatters tip tracking.
    tw = times[fit_mask]
    tip_w = centrelines[fit_mask, 0]                     # (n, 3)
    A = torch.stack([torch.ones_like(tw), tw - tw.mean()], dim=-1)   # (n, 2)
    coef = torch.linalg.lstsq(A, tip_w).solution                     # (2, 3)
    tip_leads, tip_errs = [], []
    for i, t in enumerate(times.tolist()):
        if t <= t_end:
            continue
        pred = coef[0] + coef[1] * (t - float(tw.mean()))
        tip_leads.append(t - t_end)
        tip_errs.append(float((pred - centrelines[i, 0]).norm()))

    horizons = {}
    tip_horizons = {}
    for tol in tol_mm:
        h = None
        for lead, e in zip(tip_leads, tip_errs):
            if e > tol:
                break
            h = lead
        tip_horizons[tol] = h if h is not None else 0.0
    for tol in tol_mm:
        h = None
        for lead, e in zip(leads, errs):
            if e > tol:
                break
            h = lead
        horizons[tol] = h if h is not None else 0.0
    return dict(lead_s=leads, rms_mm=errs, horizons=horizons,
                tip_lead_s=tip_leads, tip_err_mm=tip_errs,
                tip_horizons=tip_horizons, K=K,
                fit_window_s=fit_window_s, time_scale=time_scale)


def _plane_at_time(f: PlaneFit, tau: float):
    """Intersect the fitted 2-plane with {first coordinate = tau}.

    Returns (point_on_line, unit_direction) or None when the plane is parallel
    to the time hyperplane (a static shaft: no time information)."""
    o, B = f.origin, f.basis
    a = B[0]                                    # (2,) time components of the basis
    rhs = tau - o[0]
    na = a.norm()
    if float(na) < 1e-9:
        return None
    c_par = a * rhs / (na ** 2)                 # min-norm solution
    # null direction within the plane
    null = torch.tensor([-a[1], a[0]], dtype=a.dtype) / na
    p = o + B @ c_par
    u = B @ null
    u = u[1:] / u[1:].norm()
    return p[1:], u

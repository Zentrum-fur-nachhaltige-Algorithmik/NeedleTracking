"""The second Schur complement: conditioning a Gr(2,4) primitive on the
2-D ultrasound imaging plane.

Conditioning the time-sliced primitive further on the imaging plane, say z = 0
in transducer coordinates, is the same Schur complement applied to a different
row.  It yields a Gaussian on the 2-D image plane whose mean is where the
shaft crosses the slice and whose conditional mass is exactly the model's
prediction of how visible the needle is.

This holds with one prerequisite:

    THE PLANE CONDITIONING IS SINGULAR ON THE RAW PRIMITIVE.

Sigma_3D(t0) is rank 1 -- a needle along d_hat with zero transverse extent.
The conditioning denominator is n^T Sigma n = sigma_L^2 (n.d_hat)^2, which is
ZERO whenever the shaft lies in the imaging plane (n.d_hat = 0) -- i.e. exactly
in the configuration a needle tracker spends most of its time in, and the one
where the needle is most visible.  Away from it the denominator is tiny, so the
visibility read off from it is a delta function: a mathematical
line has measure zero in a plane it crosses transversally.

The fix is not a numerical guard, it is the physics.  Two variances are missing
from the raw primitive and both are measurable rather than learnable:

    r_needle   the shaft radius        (0.35 mm for 22G, 0.64 mm for 18G)
    sigma_elev the elevational (out-of-plane) beam width of the transducer,
               ~0.5-1.0 mm half-width at the focus

The first belongs to the OBJECT and enters as a transverse world-space lift
    Sigma <- Sigma + r^2 (I - d_hat d_hat^T)
which is exactly the anisotropic ("binormal") transverse lift -- except
that here it is pinned to a caliper measurement instead of being handed to the
optimizer, which is what made it pathological in the video setting.

The second belongs to the SENSOR and enters only in the conditioning
denominator, as an additive variance along n:  s <- s + sigma_elev^2.  Keeping
them separate matters: the object lift changes the in-plane footprint, the
sensor width does not.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

EPS = 1e-12
_LOG2PI = math.log(2.0 * math.pi)


def lift_by_radius(Sigma: Tensor, d_hat: Tensor, radius: Tensor) -> Tensor:
    """Physical transverse lift: Sigma + r^2 (I - d_hat d_hat^T).

    Sigma (..., 3, 3), d_hat (..., 3) unit, radius () or (...,).
    Turns the rank-1 needle into a rank-3 cylinder of radius r.
    """
    I = torch.eye(3, dtype=Sigma.dtype, device=Sigma.device)
    P = I - d_hat.unsqueeze(-1) * d_hat.unsqueeze(-2)
    r2 = torch.as_tensor(radius, dtype=Sigma.dtype, device=Sigma.device) ** 2
    if r2.dim() > 0:
        r2 = r2.reshape(*r2.shape, 1, 1)
    return Sigma + r2 * P


@dataclass
class PlaneSlice:
    """Result of conditioning N 3-D Gaussians on the plane {n.x = h}."""
    mu2: Tensor        # (N, 2) mean in plane coordinates (u1, u2)
    cov2: Tensor       # (N, 2, 2) covariance in plane coordinates
    resid: Tensor      # (N,) signed out-of-plane offset  h - n.mu
    var_n: Tensor      # (N,) conditioning variance n^T Sigma n (+ sigma_elev^2)
    log_mass: Tensor   # (N,) log N(resid; 0, var_n): the visibility likelihood
    vis: Tensor        # (N,) exp(-resid^2 / 2 var_n) in [0,1]: relative visibility
    mu3: Tensor        # (N, 3) conditional mean in 3-D (lies on the plane)


def condition_on_plane(mu3: Tensor, Sigma3: Tensor, n_hat: Tensor,
                       h: float | Tensor, u1: Tensor, u2: Tensor,
                       sigma_elev: float | Tensor = 0.0) -> PlaneSlice:
    """Second Schur complement: condition N(mu3, Sigma3) on {n.x = h}.

    mu3 (N,3), Sigma3 (N,3,3), n_hat (3,) unit, u1/u2 (3,) orthonormal basis
    of the plane.  sigma_elev is the transducer's out-of-plane beam half-width;
    it widens the conditioning variance only.

        s        = n^T Sigma n + sigma_elev^2
        e        = h - n.mu
        mu|      = mu + Sigma n e / s
        Sigma|   = Sigma - (Sigma n)(Sigma n)^T / s
        log p(e) = -0.5 (log 2pi + log s + e^2/s)
    """
    n = n_hat / n_hat.norm()
    Sn = (Sigma3 @ n)                                        # (N, 3)
    s = (Sn * n).sum(-1)                                     # (N,)
    if torch.is_tensor(sigma_elev):
        s = s + sigma_elev ** 2
    elif sigma_elev:
        s = s + float(sigma_elev) ** 2
    s = s.clamp_min(EPS)
    e = (torch.as_tensor(h, dtype=mu3.dtype, device=mu3.device)
         - (mu3 * n).sum(-1))                                # (N,)

    mu_c = mu3 + (e / s).unsqueeze(-1) * Sn                  # (N, 3)
    Sigma_c = Sigma3 - (Sn.unsqueeze(-1) * Sn.unsqueeze(-2)) / s[..., None, None]

    U = torch.stack([u1, u2], dim=-1)                        # (3, 2)
    origin = h * n
    mu2 = (mu_c - origin) @ U                                # (N, 2)
    cov2 = U.T @ Sigma_c @ U                                 # (N, 2, 2)

    log_mass = -0.5 * (_LOG2PI + torch.log(s) + e * e / s)
    vis = torch.exp(-0.5 * e * e / s)
    return PlaneSlice(mu2=mu2, cov2=cov2, resid=e, var_n=s,
                      log_mass=log_mass, vis=vis, mu3=mu_c)


def slab_mass(mu3: Tensor, Sigma3: Tensor, n_hat: Tensor, h: float,
              thickness: float) -> Tensor:
    """Fraction of the primitive's mass inside the slab |n.x - h| < T/2.

    The honest alternative to the point-conditioning `vis` when you want a
    number in [0, 1] with a physical meaning ("what fraction of this piece of
    shaft is being insonified").
    """
    n = n_hat / n_hat.norm()
    s = ((Sigma3 @ n) * n).sum(-1).clamp_min(EPS).sqrt()
    e = (mu3 * n).sum(-1) - h
    hi = (0.5 * thickness - e) / (s * math.sqrt(2.0))
    lo = (-0.5 * thickness - e) / (s * math.sqrt(2.0))
    return 0.5 * (torch.erf(hi) - torch.erf(lo))


# --------------------------------------------------------------------------- #
#  Re-entry prediction -- the output "not available from a 2-D detector at all"
# --------------------------------------------------------------------------- #

def plane_crossing_times(state, n_hat: Tensor, h: float, *,
                         t_now: float, horizon: float = 10.0):
    """When will the shaft centre next cross the imaging plane?

    Under the constant-velocity model the tip moves as
        x(t) = tip + (t - t_anchor)(a d_hat + v_perp)
    and every point of the shaft moves with the same velocity, so the signed
    out-of-plane offset of the tip is affine in t:

        e(t) = n.tip + (t - t_anchor) n.(a d_hat + v_perp) - h

    Returns (t_cross, rate) with t_cross = None if the shaft is not approaching
    the plane within `horizon` seconds.  `rate` (mm/s) is the out-of-plane
    speed, which is what sets how long a dropout will last.
    """
    n = n_hat / n_hat.norm()
    vel = state.a * state.d_hat + state.v_perp
    rate = (vel * n).sum()
    e_now = (state.tip_at(t_now) * n).sum() - h
    if rate.abs() < 1e-9:
        return None, rate
    t_cross = t_now - (e_now / rate).item()
    if t_cross < t_now or t_cross > t_now + horizon:
        return None, rate
    return t_cross, rate

"""The needle state, and its exact embedding as Gr(2,4) primitives.

WHAT THIS MODULE ESTABLISHES
----------------------------
A Gr(2,4) primitive is an affine 2-plane in R^4 = (t, x, y, z): a straight line
in R^3 moving at constant velocity.  The library exposes it as (p, q, mu, L).
Conditioning on t = t0 (`gaussian.condition_on_time`) gives

    mean(t0)  = mu_x + dt * c_world / Sigma_tt_cond
    Sigma(t0) = Sigma_3D - c_world c_world^T / Sigma_tt_cond     (rank exactly 1)

Working the algebra through for Sigma_k = [[s_aa, s_ab], [s_ab, s_bb]] gives the
three quantities a needle tracker actually wants, in closed form:

    Sigma(t0)  = sigma_L^2 * d_hat d_hat^T ,   sigma_L^2 = s_aa - s_ab^2 / s_bb
    drift      = dt * ( v_perp  +  a * d_hat )
                   v_perp = -(p x q)/(1 + p.q)             (transverse, from p,q)
                   a      = s_ab / (s_bb * lam)            (AXIAL, from Sigma_k)
    Sigma_tt   = lam^2 * s_bb ,                lam = 1/sqrt(1 + |v_perp|^2)

The axial term is the one that matters clinically and it is easy to miss: the
*line* of a Gr(2,4) primitive is invariant under sliding along itself, so the
insertion velocity of a needle -- which is almost entirely axial -- is NOT in
the (p, q) part of the parameterization at all.  It lives in the sigma_ab
channel of Sigma_k, coupled to the temporal and length scales.

`NeedleState` inverts that coupling.  Given the physically meaningful triple

    sigma_L  shaft (sub-segment) length scale, mm
    sigma_t  temporal presence width,          s
    a        axial insertion speed,            mm/s

the unique admissible Sigma_k is

    s_bb = sigma_t^2 / lam^2
    s_ab = a * sigma_t^2 / lam
    s_aa = sigma_L^2 + a^2 * sigma_t^2

which is SPD iff sigma_L > 0 -- so the chart is a bijection onto the admissible
set and imposes no constraint.  Verified numerically in tests/test_gr24_needle.py.

NUMERICAL CONDITIONING.
s_aa = sigma_L^2 + a^2 sigma_t^2 and the rendered shaft length is recovered as
s_aa - s_ab^2/s_bb, i.e. as the DIFFERENCE of two numbers whose ratio is

    1 + (a sigma_t / sigma_L)^2

So representing axial insertion costs about 2*log10(a*sigma_t/sigma_L) decimal
digits of the shaft length.  A 10 mm/s insertion with sigma_L = 0.5 mm and a
1000 s presence window has a ratio of 4e8: the shaft length is destroyed in
float32 and marginal in float64.  Two consequences, both enforced here:
  * the library's float32 default is not usable for this application; and
  * sigma_t must be kept O(seconds) and the primitive RE-ANCHORED each frame
    (tracker.propagate), rather than anchored once with a wide presence window.
With sigma_t = 5 s the ratio is 1e4 and float64 is comfortable
(measured: 1e-12 relative error, vs 4e-4 in float32).  See experiments/exp1.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
from torch import Tensor

from ._lib import GA, G, Q

EPS = 1e-12


def _unit(x: Tensor, eps: float = EPS) -> Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


# --------------------------------------------------------------------------- #
#  Sigma_k chart
# --------------------------------------------------------------------------- #

def sigma_k_from_chart(sigma_L: Tensor, sigma_t: Tensor, a: Tensor,
                       lam: Tensor) -> Tensor:
    """Build the lower-triangular L with L L^T = Sigma_k, shape (..., 2, 2).

    lam = 1/sqrt(1 + |v_perp|^2) = sqrt((1 + p.q)/2) is the chart factor the
    library calls `time_scale`; it depends only on the transverse velocity.
    """
    s_bb = sigma_t ** 2 / lam ** 2
    s_ab = a * sigma_t ** 2 / lam
    s_aa = sigma_L ** 2 + a ** 2 * sigma_t ** 2
    # Cholesky of [[s_aa, s_ab], [s_ab, s_bb]] -- closed form, differentiable.
    l00 = torch.sqrt(s_aa.clamp_min(EPS))
    l10 = s_ab / l00
    l11 = torch.sqrt((s_bb - l10 ** 2).clamp_min(EPS))
    zero = torch.zeros_like(l00)
    row0 = torch.stack([l00, zero], dim=-1)
    row1 = torch.stack([l10, l11], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def chart_from_sigma_k(Sigma_k: Tensor, lam: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Inverse of `sigma_k_from_chart`: (sigma_L, sigma_t, a)."""
    s_aa = Sigma_k[..., 0, 0]
    s_ab = Sigma_k[..., 0, 1]
    s_bb = Sigma_k[..., 1, 1]
    sigma_t = torch.sqrt((lam ** 2 * s_bb).clamp_min(EPS))
    a = s_ab / (s_bb.clamp_min(EPS) * lam)
    sigma_L = torch.sqrt((s_aa - s_ab ** 2 / s_bb.clamp_min(EPS)).clamp_min(EPS))
    return sigma_L, sigma_t, a


# --------------------------------------------------------------------------- #
#  Needle state
# --------------------------------------------------------------------------- #

@dataclass
class NeedleState:
    """One rigid needle shaft, as a Gr(2,4) 2-plane in spacetime.

    All tensors are 0-d / (3,) so a state is a single needle; the chain of
    collinear sub-primitives used for rendering is generated on demand by
    `to_gaussian_params`.

    d_hat        (3,)  unit shaft direction, pointing tip-wards
    v_perp       (3,)  transverse drift velocity, mm/s (component along d_hat
                       is a gauge direction and is projected out)
    a            ()    axial insertion speed, mm/s (positive = advancing)
    tip          (3,)  tip position at t_anchor, mm, in transducer coords
    t_anchor     ()    reference time, s
    length       ()    modelled shaft length behind the tip, mm
    radius       ()    needle radius, mm -- the PHYSICAL world-space lift
    sigma_t      ()    temporal presence width, s.  NOT free: see the
                       conditioning note below -- keep it O(seconds) and
                       re-anchor every frame.
    log_amp      ()    log echo amplitude
    """
    d_hat: Tensor
    v_perp: Tensor
    a: Tensor
    tip: Tensor
    t_anchor: Tensor
    length: Tensor
    radius: Tensor
    sigma_t: Tensor
    log_amp: Tensor

    # ---- constructors ----------------------------------------------------- #
    @staticmethod
    def make(d_hat, tip, *, a=10.0, v_perp=(0.0, 0.0, 0.0), t_anchor=0.0,
             length=30.0, radius=0.35, sigma_t=5.0, log_amp=0.0,
             dtype=torch.float64, device="cpu") -> "NeedleState":
        def T(x):
            return torch.as_tensor(x, dtype=dtype, device=device)
        d = _unit(T(d_hat))
        v = T(v_perp)
        v = v - (v * d).sum() * d                       # strip the gauge part
        return NeedleState(d_hat=d, v_perp=v, a=T(a), tip=T(tip),
                           t_anchor=T(t_anchor), length=T(length),
                           radius=T(radius), sigma_t=T(sigma_t),
                           log_amp=T(log_amp))

    # ---- derived ---------------------------------------------------------- #
    @property
    def lam(self) -> Tensor:
        """lam = 1/sqrt(1+|v_perp|^2) = sqrt((1+p.q)/2)."""
        return 1.0 / torch.sqrt(1.0 + (self.v_perp * self.v_perp).sum())

    def tip_at(self, t) -> Tensor:
        """Ground-truth tip position under the constant-velocity model."""
        dt = torch.as_tensor(t, dtype=self.tip.dtype) - self.t_anchor
        return self.tip + dt * (self.a * self.d_hat + self.v_perp)

    def anchor_centre(self) -> Tensor:
        """Spatial anchor mu_x: the centre of the modelled shaft segment."""
        return self.tip - 0.5 * self.length * self.d_hat

    # ---- embedding into the library ---------------------------------------- #
    def to_gaussian_params(self, n_seg: int = 15, *, overlap: float = 1.0
                           ) -> GA.GaussianParams:
        """Embed as `n_seg` collinear Gr(2,4) primitives tiling the shaft.

        A single primitive renders as a Gaussian-tapered streak; a real shaft
        is a segment of near-uniform brightness.  n_seg collinear primitives
        sharing (d_hat, v_perp, a) -- i.e. lying in n_seg PARALLEL 2-planes of
        R^4 -- tile it.  This is also the short chain that would model bevel
        curvature, with the curvature coupling set to zero here.
        """
        d = _unit(self.d_hat)
        v = self.v_perp - (self.v_perp * d).sum() * d
        lam = 1.0 / torch.sqrt(1.0 + (v * v).sum())

        # sub-segment centres, from tip backwards along -d_hat
        k = torch.arange(n_seg, dtype=d.dtype, device=d.device)
        frac = (k + 0.5) / n_seg                        # in (0, 1)
        offs = -frac * self.length                      # 0 = tip, -length = hub
        centres = self.tip.unsqueeze(0) + offs.unsqueeze(-1) * d.unsqueeze(0)

        sigma_L = overlap * self.length / (2.0 * n_seg)  # half-spacing
        sigma_L = sigma_L.expand(n_seg) if sigma_L.dim() else sigma_L.repeat(n_seg)
        sigma_t = self.sigma_t.repeat(n_seg)
        a = self.a.repeat(n_seg)
        L = sigma_k_from_chart(sigma_L, sigma_t, a, lam.repeat(n_seg))

        p, q = G.dv_to_pq(d.unsqueeze(0).expand(n_seg, 3),
                          v.unsqueeze(0).expand(n_seg, 3))
        mu = torch.cat([self.t_anchor.repeat(n_seg).unsqueeze(-1), centres], dim=-1)
        amp = torch.exp(self.log_amp).clamp(1e-6, 1.0 - 1e-6).repeat(n_seg)
        return GA.GaussianParams(
            p_im=Q.imag(p), q_im=Q.imag(q), mu=mu, L=L,
            opacity=amp, color=torch.ones(n_seg, 3, dtype=d.dtype, device=d.device),
        )

    def condition_on_time(self, t: float, n_seg: int = 15, *, overlap: float = 1.0):
        """Slice at time t -> (means (K,3), covs (K,3,3), w_t (K,)).

        Straight through the library: compute_derived + condition_on_time.
        The returned covariance is rank 1 -- `slice.lift_by_radius` turns it
        into the physical needle cylinder.
        """
        params = self.to_gaussian_params(n_seg, overlap=overlap)
        derived = GA.compute_derived(params)
        tc = GA.condition_on_time(params, derived, float(t))
        return tc.V_3D_t, tc.Sigma_3D_t, tc.w_t, tc.alpha_eff

    def condition_on_time_direct(self, t: float, n_seg: int = 15, *,
                                 overlap: float = 1.0):
        """The same slice as `condition_on_time`, WITHOUT the Gr(2,4) round trip.

        This is the second evaluation of the time slice, compared with the
        library path in F16.  F1 gives the conditioned quantities in closed form

            Sigma_3D(t0) = sigma_L^2 d d^T
            drift        = a d_hat + v_perp

        so for a straight, constant-velocity shaft the whole
        `dv_to_pq -> compute_derived -> condition_on_time` path reduces to two
        lines that can be written down directly.  Everything downstream --
        `lift_by_radius`, `condition_on_plane`, the visibility scalar, the
        likelihood -- is unchanged, so a tracker swapping this in differs from
        the Gr(2,4) tracker in exactly one respect: where the per-frame
        covariance came from.

        `w_t` is 1 here.  The temporal weight is `exp(-(t - t_anchor)^2 / ...)`
        and `tracker.propagate` re-anchors every frame (which F6 requires on
        numerical grounds anyway), so the tracker only ever evaluates this at
        dt = 0.  Away from the anchor the two paths are NOT interchangeable and
        the test asserts equality only where the tracker actually operates.
        """
        d = _unit(self.d_hat)
        v = self.v_perp - (self.v_perp * d).sum() * d

        k = torch.arange(n_seg, dtype=d.dtype, device=d.device)
        frac = (k + 0.5) / n_seg
        offs = -frac * self.length
        centres = self.tip.unsqueeze(0) + offs.unsqueeze(-1) * d.unsqueeze(0)

        dt = torch.as_tensor(t, dtype=d.dtype) - self.t_anchor
        mu3 = centres + dt * (self.a * d + v).unsqueeze(0)

        sigma_L = overlap * self.length / (2.0 * n_seg)
        Sig3 = (sigma_L ** 2) * (d.unsqueeze(-1) * d.unsqueeze(-2)).unsqueeze(0)
        Sig3 = Sig3.expand(n_seg, 3, 3)

        w_t = torch.ones(n_seg, dtype=d.dtype, device=d.device)
        amp = torch.exp(self.log_amp).clamp(1e-6, 1.0 - 1e-6).repeat(n_seg)
        return mu3, Sig3, w_t, amp * w_t

    # ---- packing for the optimizer ----------------------------------------- #
    def pack(self) -> Tensor:
        """Free coordinates: [d_hat(3), v_perp(3), a, tip(3), log_amp] -> (11,)."""
        return torch.cat([self.d_hat, self.v_perp, self.a.reshape(1),
                          self.tip, self.log_amp.reshape(1)])

    @staticmethod
    def unpack(z: Tensor, template: "NeedleState") -> "NeedleState":
        d = _unit(z[0:3])
        v = z[3:6]
        v = v - (v * d).sum() * d
        return replace(template, d_hat=d, v_perp=v, a=z[6], tip=z[7:10],
                       log_amp=z[10])

    def detach(self) -> "NeedleState":
        return NeedleState(**{k: getattr(self, k).detach()
                              for k in self.__dataclass_fields__})


def state_from_two_tips(tip0: Tensor, tip1: Tensor, t0: float, t1: float,
                        **kw) -> NeedleState:
    """Initialise from two observed tip positions (the bootstrap procedure)."""
    dt = t1 - t0
    vel = (tip1 - tip0) / dt
    d = _unit(vel) if vel.norm() > EPS else _unit(tip1 - tip0)
    a = (vel * d).sum()
    v_perp = vel - a * d
    return NeedleState.make(d_hat=d, tip=tip1, a=a, v_perp=v_perp,
                            t_anchor=t1, **kw)

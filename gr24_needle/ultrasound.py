"""B-mode forward model for a Gr(2,4) needle.

Transducer frame (mm), linear array:
    x  lateral      (image columns, 0 at the probe centre)
    y  axial/depth  (image rows, 0 at the probe face, +y into tissue)
    z  elevational  (out of plane; the imaging plane is z = 0)

The beam direction is +y everywhere (a linear array, no steering), which is
what makes the specular dropout a function of a single angle.

PIPELINE (each step is either library code or a few lines of Schur algebra):
    1. condition_on_time(t)              -> K rank-1 needles in R^3   [library]
    2. lift_by_radius(r_needle)          -> K cylinders               [slice.py]
    3. condition_on_plane(z = 0)         -> K 2-D Gaussians + visibility
    4. specular_response(angle(d, beam)) -> the steep-angle dropout
    5. splat, combine by max             -> B-mode envelope image
    6. Rayleigh speckle NLL              -> the likelihood
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import torch
from torch import Tensor

from . import slice as sl

EPS = 1e-12


# --------------------------------------------------------------------------- #
#  Cached constant tensors
#
#  These were rebuilt on EVERY property access and every render call: the four
#  unit vectors are literals, `pixel_grid` is a 225x192x2 linspace/meshgrid, and
#  the PSF is a 2x2 diag.  At n_seg=20 the grid rebuild alone was ~0.23 ms of a
#  ~20 ms render, and the property accesses are hit several times per call.
#  They depend only on the probe's scalar fields, so they are cached by value.
#
#  The returned tensors are SHARED -- callers must not mutate them in place.
#  Every current call site only reads (broadcasts, subtracts), which is why
#  this is safe; keep it that way.
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=None)
def _unit_vectors(dtype: torch.dtype):
    """(n_hat, u1, u2, beam) -- the transducer frame, which is fixed."""
    return (torch.tensor([0.0, 0.0, 1.0], dtype=dtype),
            torch.tensor([1.0, 0.0, 0.0], dtype=dtype),
            torch.tensor([0.0, 1.0, 0.0], dtype=dtype),
            torch.tensor([0.0, 1.0, 0.0], dtype=dtype))


@lru_cache(maxsize=None)
def _pixel_grid(width: float, depth: float, nx: int, ny: int,
                dtype: torch.dtype) -> Tensor:
    xs = torch.linspace(-width / 2, width / 2, nx, dtype=dtype)
    ys = torch.linspace(0.0, depth, ny, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


@lru_cache(maxsize=None)
def _psf_cov(psf_lat: float, psf_ax: float, dtype: torch.dtype) -> Tensor:
    """Additive imaging-PSF covariance in plane coordinates."""
    return torch.diag(torch.tensor([psf_lat ** 2, psf_ax ** 2], dtype=dtype))


@dataclass
class Probe:
    """Linear-array B-mode geometry and beam physics."""
    width: float = 38.4          # mm, lateral field of view
    depth: float = 45.0          # mm, imaging depth
    nx: int = 192                # image columns
    ny: int = 225                # image rows
    sigma_elev: float = 0.60     # mm, out-of-plane beam half-width (1 sigma)
    psf_lat: float = 0.35        # mm, lateral point-spread 1 sigma
    psf_ax: float = 0.20         # mm, axial point-spread 1 sigma
    kappa_spec: float = 0.50     # specular width: |cos(beam, d)| scale
    floor: float = 0.02          # background echogenicity
    dtype: torch.dtype = torch.float64

    @property
    def n_hat(self) -> Tensor:
        return _unit_vectors(self.dtype)[0]

    @property
    def u1(self) -> Tensor:                       # lateral -> image x
        return _unit_vectors(self.dtype)[1]

    @property
    def u2(self) -> Tensor:                       # depth -> image y
        return _unit_vectors(self.dtype)[2]

    @property
    def beam(self) -> Tensor:
        return _unit_vectors(self.dtype)[3]

    def pixel_grid(self) -> Tensor:
        """(ny, nx, 2) plane coordinates (lateral, depth) of every pixel centre."""
        return _pixel_grid(self.width, self.depth, self.nx, self.ny, self.dtype)

    @property
    def psf_cov(self) -> Tensor:
        """(2, 2) additive imaging-PSF covariance in plane coordinates."""
        return _psf_cov(self.psf_lat, self.psf_ax, self.dtype)

    @property
    def mm_per_px(self) -> float:
        return self.width / (self.nx - 1)


def specular_response(d_hat: Tensor, beam: Tensor, kappa: float) -> Tensor:
    """Echo attenuation from steep insertion.

    A needle shaft is a specular cylindrical reflector: energy returns to the
    array when the beam meets it at normal incidence (beam PERPENDICULAR to the
    shaft) and is mirrored away otherwise.  With psi = angle(d_hat, beam),

        R = exp( -cos^2(psi) / (2 kappa^2) )

    so R = 1 for a horizontal needle and falls off as the insertion angle from
    the horizontal grows.  kappa = 0.5 puts the half-response at ~36 deg, which
    is the range clinicians report for an unenhanced 21G needle in a linear
    probe.  The angle is a MODEL PARAMETER here, not an image measurement.
    """
    cos_psi = ((d_hat * beam).sum(-1)
               / (d_hat.norm(dim=-1) * beam.norm(dim=-1)))
    return torch.exp(-cos_psi ** 2 / (2.0 * kappa ** 2))


def render(state, t: float, probe: Probe, *, n_seg: int = 24,
           return_parts: bool = False, grid: Tensor | None = None,
           direct: bool = False):
    """Render the needle into a B-mode intensity image at time t.

    Returns (ny, nx) in [0, 1) (no speckle -- that is `add_speckle`).

    `grid` optionally replaces `probe.pixel_grid()` with any (H, W, 2) array of
    plane coordinates -- normally a CROP of the full grid.  The splat is the
    whole cost of a render (a (K, ny, nx, 2) difference tensor, 13.8 MB at the
    production size), and it is linear in the pixel count, so rendering only the
    pixels the loss actually looks at is the single largest saving available.
    See `tracker.fit_frame`, which crops to the bounding box of the ROI mask --
    exact, because the mask is zero everywhere outside it.
    """
    # `direct=True` skips the Gr(2,4) round trip and writes the conditioned
    # mean and covariance down from F1's closed form (F16); everything
    # downstream of this line is identical.
    cond = (state.condition_on_time_direct if direct else state.condition_on_time)
    mu3, Sig3, w_t, alpha = cond(t, n_seg=n_seg)
    d = state.d_hat / state.d_hat.norm()
    d_b = d.unsqueeze(0).expand(mu3.shape[0], 3)
    Sig3 = sl.lift_by_radius(Sig3, d_b, state.radius)

    ps = sl.condition_on_plane(mu3, Sig3, probe.n_hat, 0.0, probe.u1, probe.u2,
                               sigma_elev=probe.sigma_elev)

    # imaging PSF: an additive 2-D blur in plane coordinates
    cov2 = ps.cov2 + _psf_cov(probe.psf_lat, probe.psf_ax, Sig3.dtype)

    R = specular_response(d, probe.beam, probe.kappa_spec)
    amp = alpha * ps.vis * R                                   # (K,)

    if grid is None:
        grid = probe.pixel_grid()                              # (ny, nx, 2)
    diff = grid.unsqueeze(0) - ps.mu2[:, None, None, :]        # (K, ny, nx, 2)
    inv = torch.linalg.inv(cov2)                               # (K, 2, 2)
    m = torch.einsum("kabi,kij,kabj->kab", diff, inv, diff)
    # The K sub-primitives are one continuous reflector sampled at K points,
    # NOT K independent scatterers, so they combine by max, not by alpha
    # compositing.  Compositing 24 overlapping sub-Gaussians saturates to 1 and
    # would hide exactly the amplitude effects (specular dropout, out-of-plane
    # fade) that this study is about.  Each sub-Gaussian is normalised to unit
    # PEAK, not unit mass: a shaft is a constant-brightness reflector.
    g = torch.exp(-0.5 * m) * amp[:, None, None]
    img = g.amax(dim=0)

    if return_parts:
        return img, dict(slice=ps, amp=amp, R=R, cov2=cov2, mu3=mu3, Sig3=Sig3)
    return img


def clutter_field(probe: Probe, gen: torch.Generator, n_blobs: int = 11,
                  gain: float = 0.50, n_linear: int = 3) -> Tensor:
    """Static tissue echo: bright interfaces and fascial planes.

    Generated ONCE per sequence, not per frame -- tissue does not resample
    itself at 20 Hz.  These are the structured distractors that break
    intensity-threshold needle detectors, and (unlike speckle) they do not
    average away over time.
    """
    grid = probe.pixel_grid()
    out = torch.zeros(grid.shape[:2], dtype=probe.dtype)
    for i in range(n_blobs):
        cx = (torch.rand(1, generator=gen, dtype=probe.dtype) - 0.5) * probe.width
        cy = torch.rand(1, generator=gen, dtype=probe.dtype) * probe.depth
        ang = torch.rand(1, generator=gen, dtype=probe.dtype) * math.pi
        if i < n_linear:      # deliberately needle-like distractors
            ln = 6.0 + 6.0 * torch.rand(1, generator=gen, dtype=probe.dtype)
            wd = 0.25 + 0.20 * torch.rand(1, generator=gen, dtype=probe.dtype)
        else:                 # diffuse tissue interfaces
            ln = 2.0 + 6.0 * torch.rand(1, generator=gen, dtype=probe.dtype)
            wd = 0.60 + 0.90 * torch.rand(1, generator=gen, dtype=probe.dtype)
        ca, sa = torch.cos(ang), torch.sin(ang)
        dx = grid[..., 0] - cx
        dy = grid[..., 1] - cy
        u = ca * dx + sa * dy
        v = -sa * dx + ca * dy
        b = gain * torch.exp(-0.5 * (u / ln) ** 2 - 0.5 * (v / wd) ** 2)
        out = 1.0 - (1.0 - out) * (1.0 - b.clamp(0, 0.999))
    return out


def compose(needle: Tensor, background: Tensor) -> Tensor:
    """B-mode envelope of needle + tissue: saturating (over) composition."""
    return 1.0 - (1.0 - needle.clamp(0, 1 - 1e-9)) * (1.0 - background.clamp(0, 1 - 1e-9))


def add_speckle(img: Tensor, probe: Probe, gen: torch.Generator,
                snr_floor: float = 0.02) -> Tensor:
    """Fully-developed speckle: multiplicative Rayleigh with unit mean.

    B-mode envelope y = x * n with n ~ Rayleigh(sigma), E[n] = sigma sqrt(pi/2),
    so sigma = sqrt(2/pi) makes the speckle UNIT MEAN and the clean image the
    conditional expectation of the observation.  Getting this normalisation
    wrong (an earlier version divided by an extra sqrt(2), giving E[n] = 0.707)
    dims every observation by a constant and shows up as a systematically low
    echo-amplitude calibration -- which is exactly how it was caught.
    """
    base = img + snr_floor
    u = torch.rand(img.shape, generator=gen, dtype=img.dtype).clamp_min(1e-12)
    ray = torch.sqrt(-2.0 * torch.log(u)) * math.sqrt(2.0 / math.pi)
    return (base * ray).clamp(0.0, 5.0)


# --------------------------------------------------------------------------- #
#  Likelihoods
# --------------------------------------------------------------------------- #

def nll_l2(pred: Tensor, obs: Tensor, sigma: float = 0.25) -> Tensor:
    return 0.5 * ((pred - obs) ** 2).mean() / sigma ** 2


def nll_rayleigh(pred: Tensor, obs: Tensor, floor: float = 0.02) -> Tensor:
    """Negative log-likelihood of a Rayleigh envelope with mean `pred`.

    y ~ Rayleigh(s),  E[y] = s sqrt(pi/2)  =>  s = mean / sqrt(pi/2).
        -log p(y) = -log y + 2 log s + y^2 / (2 s^2)
    Dropping the y-only term (constant in the parameters):
        NLL = 2 log s + y^2 / (2 s^2)
    This is the speckle-appropriate negative log-likelihood;
    unlike L2 it is scale-aware, so a dim prediction over a bright pixel is
    penalised far more than the reverse.
    """
    s = (pred + floor) / math.sqrt(math.pi / 2.0)
    return (2.0 * torch.log(s) + obs ** 2 / (2.0 * s ** 2)).mean()


# --------------------------------------------------------------------------- #
#  Ground-truth path (simulator): an arbitrary, possibly CURVED shaft
# --------------------------------------------------------------------------- #

def render_centreline(pts: Tensor, tangents: Tensor, seg_sigma: float,
                      radius: float, amp: float, probe: Probe) -> Tensor:
    """Render a shaft given sampled centreline points and local tangents.

    Same optics as `render` but with no straight-line or constant-velocity
    assumption, so the simulator can produce a genuinely bevel-curved needle
    that the Gr(2,4) model must then approximate.  For a straight shaft this
    agrees with `render` to floating point (tests/test_forward.py).
    """
    K = pts.shape[0]
    d = tangents / tangents.norm(dim=-1, keepdim=True)
    I = torch.eye(3, dtype=pts.dtype)
    ddT = d.unsqueeze(-1) * d.unsqueeze(-2)
    Sig3 = seg_sigma ** 2 * ddT + radius ** 2 * (I - ddT)

    ps = sl.condition_on_plane(pts, Sig3, probe.n_hat, 0.0, probe.u1, probe.u2,
                               sigma_elev=probe.sigma_elev)
    cov2 = ps.cov2 + _psf_cov(probe.psf_lat, probe.psf_ax, pts.dtype)
    R = specular_response(d, probe.beam.unsqueeze(0).expand(K, 3), probe.kappa_spec)
    a = amp * ps.vis * R

    grid = probe.pixel_grid()
    diff = grid.unsqueeze(0) - ps.mu2[:, None, None, :]
    inv = torch.linalg.inv(cov2)
    m = torch.einsum("kabi,kij,kabj->kab", diff, inv, diff)
    g = torch.exp(-0.5 * m) * a[:, None, None]
    return g.amax(dim=0)

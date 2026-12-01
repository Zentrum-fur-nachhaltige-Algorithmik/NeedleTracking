"""Synthetic insertion sequences with ground truth.

The regimes are chosen to hit exactly the failure modes that are the open
problem for ultrasound needle tracking, plus the assumption the whole approach
rests on:

  in_plane   baseline: shaft in the imaging plane throughout.
  oblique    the shaft is inserted at a small azimuth to the plane, so the TIP
             leaves the slice while the mid-shaft is still visible.  This is
             the clinically dangerous case -- "where is the tip?" -- and the
             one where a 2-D detector has nothing to report.
  dropout    the sonographer's hand drifts elevationally, carrying the whole
             needle out of the slice; at t_reaim the operator corrects and it
             comes back.  Tests coasting through a total dropout, and the
             (im)possibility of predicting the return.
  exit_cv    a dropout produced by a CONSTANT relative elevational velocity,
             so the whole motion is inside the Gr(2,4) model class.  This is
             the clean test of "the tracker does not lose it, it continues to
             propagate the 3-D pose".
  steep      52 deg insertion: geometrically in-plane, but the specular return
             collapses and the shaft fades.
  bevel      constant-curvature bevel arc (R = 320 mm, an 18G needle in soft
             tissue), so the straight-shaft assumption is violated by a known
             amount.  Follow-the-leader: the shaft occupies the arc the tip
             already traced, so the whole shaft is curved, not just the tip.

Probe drift is modelled as a time-varying elevational offset applied to the
needle in transducer coordinates.  Note that this is NOT representable by a
Gr(2,4) primitive when it is non-monotonic -- which is the point of `dropout`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor

from .geometry import NeedleState
from . import ultrasound as us
from . import slice as sl

DT = torch.float64


@dataclass
class Sequence:
    frames: Tensor            # (T, ny, nx) observed (clutter + speckle)
    clean: Tensor             # (T, ny, nx) noiseless needle-only render
    background: Tensor        # (ny, nx) static tissue echo, ground truth
    pre_frames: Tensor        # (P, ny, nx) pre-insertion reference frames
    times: Tensor             # (T,)
    tip_gt: Tensor            # (T, 3) mm, transducer coords
    dir_gt: Tensor            # (T, 3) unit tangent at the tip
    centrelines: Tensor       # (T, P, 3) full annotated shaft
    vis_gt: Tensor            # (T,) fraction of shaft mass inside the slab
    tip_vis_gt: Tensor        # (T,) is the TIP itself inside the slab
    probe: us.Probe
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.times)


# --------------------------------------------------------------------------- #

REGIMES = {
    #            azim   incl   z0     drift(t) knots            curvature
    "in_plane": dict(azim=0.0, incl=18.0, z0=0.0,  drift=None,  curv=0.0),
    "oblique":  dict(azim=4.5, incl=18.0, z0=-0.3, drift=None,  curv=0.0),
    "dropout":  dict(azim=0.0, incl=18.0, z0=0.0,
                     drift=[(0.0, 0.0), (0.9, -2.6), (1.6, -2.6), (2.3, 0.2)],
                     curv=0.0),
    # A dropout caused entirely by CONSTANT-VELOCITY relative motion, i.e. one
    # that IS inside the Gr(2,4) model class.  This is the clean test of the
    # coasting claim: everything the tracker needs is in the model, so any
    # error is estimator error, not model error.  Contrast with "dropout",
    # where the drift stops and reverses -- an exogenous event no needle model
    # can forecast (exp2 E2.3).
    "exit_cv":  dict(azim=0.0, incl=18.0, z0=0.9,
                     drift=[(0.0, 0.0), (10.0, -15.0)], curv=0.0),
    "steep":    dict(azim=0.0, incl=52.0, z0=0.0,  drift=None,  curv=0.0),
    "bevel":    dict(azim=1.2, incl=20.0, z0=-0.5, drift=None,  curv=1.0 / 320.0),
}


def _drift_at(knots, t: float) -> float:
    """Piecewise-linear elevational probe drift, mm."""
    if not knots:
        return 0.0
    if t <= knots[0][0]:
        return knots[0][1]
    for (t0, z0), (t1, z1) in zip(knots, knots[1:]):
        if t <= t1:
            return z0 + (z1 - z0) * (t - t0) / (t1 - t0)
    return knots[-1][1]


def _arc_pose(s: float, tip0: Tensor, d0: Tensor, curvature: float,
              bend_axis: Tensor):
    """Position and tangent at arc length s along a constant-curvature arc."""
    if abs(curvature) < 1e-12:
        return tip0 + s * d0, d0
    R = 1.0 / curvature
    th = s / R
    n = torch.cross(bend_axis, d0, dim=-1)
    n = n / n.norm()
    d = math.cos(th) * d0 + math.sin(th) * n
    pos = tip0 + R * (math.sin(th) * d0 + (1 - math.cos(th)) * n)
    return pos, d / d.norm()


def make_sequence(regime: str = "oblique", *, n_frames: int = 60,
                  fps: float = 20.0, speed: float = 10.0, length: float = 32.0,
                  radius: float = 0.35, seed: int = 0,
                  probe: us.Probe | None = None, n_seg: int = 32,
                  n_annot: int = 48, clutter: bool = True,
                  amp: float = 0.92,
                  overrides: dict | None = None) -> Sequence:
    """`overrides` replaces individual regime parameters (azim, incl, z0, drift,
    curv) without defining a new named regime.  The six named regimes are
    hand-picked illustrative cases; a clinician's first question is instead
    "does this work at MY angle, MY gauge, MY depth", which is a sweep over
    these parameters rather than a sixth anecdote.  That sweep is 3c:
    `experiments/fanout.py --sweep` locally, or `modal_fanout.py --sweep`.
    """
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; have {sorted(REGIMES)}")
    R = dict(REGIMES[regime])
    if overrides:
        unknown = set(overrides) - set(R)
        if unknown:
            raise ValueError(f"unknown regime override(s): {sorted(unknown)}; "
                             f"settable: {sorted(R)}")
        R.update(overrides)
    probe = probe or us.Probe()
    gen = torch.Generator().manual_seed(seed)

    az, inc = math.radians(R["azim"]), math.radians(R["incl"])
    d0 = torch.tensor([math.cos(inc) * math.cos(az), math.sin(inc),
                       math.cos(inc) * math.sin(az)], dtype=DT)
    d0 = d0 / d0.norm()
    tip0 = torch.tensor([-6.0, 10.0, R["z0"]], dtype=DT)
    bend_axis = torch.tensor([0.0, 0.0, 1.0], dtype=DT)
    curv, drift = R["curv"], R["drift"]

    bg = us.clutter_field(probe, gen) if clutter else torch.zeros(
        probe.ny, probe.nx, dtype=DT)
    pre = torch.stack([us.add_speckle(bg, probe, gen) for _ in range(8)])

    times = torch.arange(n_frames, dtype=DT) / fps
    seg_sigma = length / (2.0 * n_seg)
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=DT)

    frames, clean, tips, dirs, cls, vis, tvis = [], [], [], [], [], [], []
    for t in times.tolist():
        dz = _drift_at(drift, t) * ez
        s_tip = speed * t

        def at(offset):
            p_, d_ = _arc_pose(s_tip - offset, tip0, d0, curv, bend_axis)
            return p_ + dz, d_

        # render chain
        offs = ((torch.arange(n_seg, dtype=DT) + 0.5) / n_seg * length).tolist()
        pd = [at(o) for o in offs]
        pts = torch.stack([x[0] for x in pd]); tans = torch.stack([x[1] for x in pd])
        img = us.render_centreline(pts, tans, seg_sigma, radius, amp, probe)
        obs = us.add_speckle(us.compose(img, bg), probe, gen)

        # annotation chain (denser, uniform in arc length from the tip)
        aoffs = torch.linspace(0.0, length, n_annot, dtype=DT).tolist()
        cl = torch.stack([at(o)[0] for o in aoffs])

        tip, dtip = at(0.0)
        I = torch.eye(3, dtype=DT); ddT = tans.unsqueeze(-1) * tans.unsqueeze(-2)
        S3 = seg_sigma ** 2 * ddT + radius ** 2 * (I - ddT)
        m = sl.slab_mass(pts, S3, probe.n_hat, 0.0, 2.0 * probe.sigma_elev)

        frames.append(obs); clean.append(img); tips.append(tip); dirs.append(dtip)
        cls.append(cl); vis.append(m.mean()); tvis.append(m[0])

    return Sequence(
        frames=torch.stack(frames), clean=torch.stack(clean),
        background=bg, pre_frames=pre, times=times,
        tip_gt=torch.stack(tips), dir_gt=torch.stack(dirs),
        centrelines=torch.stack(cls), vis_gt=torch.stack(vis),
        tip_vis_gt=torch.stack(tvis), probe=probe, name=regime,
        meta=dict(speed=speed, length=length, radius=radius, curvature=curv,
                  fps=fps, azim_deg=R["azim"], incl_deg=R["incl"], z0=R["z0"],
                  drift=drift, seed=seed, tip0=tip0, d0=d0, amp=amp,
                  n_seg=n_seg, seg_sigma=seg_sigma, bend_axis=bend_axis))

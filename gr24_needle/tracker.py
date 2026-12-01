"""MAP tracker over the Gr(2,4) needle state.

The state is 11 numbers (d_hat 3, v_perp 3, a, tip 3, log_amp), so this is a
completely different computational regime from the video application: there is
no densification, no pruning, and the whole per-frame problem is a small
smooth optimisation, so gradient-based MAP per frame is cheap.

Per frame we minimise, warm-started from the propagated previous state,

    NLL(observation | state)                         speckle likelihood, SUMMED
  + 0.5 |tip - tip_pred|^2 / sig_tip^2               constant-velocity prior
  + 0.5 (1 - (d.d_pred)^2) / sig_dir^2               direction process noise
  + 0.5 (a - a_pred)^2 / sig_a^2  + ... etc.

The weights are process-noise standard deviations, not gains, and the data term
is a total rather than a mean, so the two are commensurable.

When the needle is out of plane the likelihood goes flat -- the image contains
no needle -- and the motion prior carries the estimate.  That is the "coasting"
behaviour being tested, and it is not a special case in the code: it happens
because the forward model predicts a blank image there too.

TWO THINGS THAT ARE NOT OPTIONAL, both of them findings rather than choices:

  * a BACKGROUND model (a pre-insertion reference frame).  Without one, every
    bright tissue interface is an unexplained observation and the speckle
    likelihood drags the needle onto the nearest one.  Ablated in exp3.
  * a CALIBRATED echo amplitude, and an initialisation that is deliberately OFF
    the imaging plane.  The forward model is exactly invariant under reflection
    about the imaging plane, so the in-plane configuration a 2-D detector hands
    you is a critical point of the likelihood; and with the amplitude free it is
    degenerate with the out-of-plane offset.  See exp7 and
    `initialise_from_frame`.

`laplace_covariance` reports the posterior covariance by finite-differencing
the Hessian at the optimum, so the tracker can state a covariance rather
than a point estimate.  exp6 measures how well calibrated it is.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import torch
from torch import Tensor

from .geometry import NeedleState
from . import ultrasound as us
from . import slice as sl


@dataclass
class TrackerConfig:
    """Weights are proper log-prior sigmas, not arbitrary gains."""
    n_seg: int = 24
    iters: int = 90
    likelihood: str = "rayleigh"     # or "l2"
    lr_dir: float = 0.02             # unit-vector coordinates
    lr_vel: float = 0.6              # mm/s
    lr_pos: float = 0.5              # mm
    lr_amp: float = 0.05
    sig_tip: float = 2.0             # mm, per-frame process noise on the tip
    sig_dir: float = 0.06            # rad, per-frame process noise on direction
    sig_a: float = 6.0               # mm/s, process noise on axial speed
    sig_v: float = 2.0               # mm/s, process noise on transverse velocity
    # The echo amplitude is degenerate with the out-of-plane offset WHENEVER
    # THE SHAFT IS PARALLEL TO THE IMAGING PLANE (exp7.3): both act only on the
    # brightness.  An oblique shaft breaks the degeneracy by itself, via the
    # brightness gradient along it -- which is why the exp3 ablation on
    # `oblique` shows no penalty for leaving it free.  Freeze it when the
    # azimuth is small; there it is the difference between an estimate and a
    # guess.
    free_amp: bool = False
    sig_amp: float = 0.6             # loose, and only used during calibration
    # Amplitude from an OFFLINE calibration (known gauge, known machine gain).
    # A property of the equipment, not of the pose.  None => fit it once on the
    # bootstrap frame and freeze (works only if the shaft is in the plane then).
    amp_calibrated: float | None = None
    roi_mm: float = 0.0              # >0: evaluate the loss only near the shaft
    # Fuse the 2-D detector's endpoint as a measurement of the AXIAL coordinate.
    # exp11 decomposes the tip error in the shaft frame and finds it is 100%
    # axial in the worst frame of all six runs, while transverse and elevational
    # sit at 0.02-0.19 mm.  The geometry is weak along the shaft for a real
    # reason -- a needle sliding inside its own silhouette barely changes the
    # image -- and that is precisely the direction a 2-D detector measures
    # DIRECTLY, by reporting the end of the bright run.  So the two are
    # complementary, and this is the term that exploits it: it constrains only
    # the component along the shaft and leaves the other two to the geometry.
    # Second evaluation of the time slice (F16): build the per-frame covariance
    # directly from F1's closed form
    # instead of routing through dv_to_pq / compute_derived / condition_on_time.
    # Same state, same kinematics, same priors, same optimiser, same likelihood
    # -- the single difference is the provenance of Sigma_3D(t).
    direct_conditioning: bool = False
    use_endpoint: bool = False
    sig_endpoint: float = 0.5        # mm, 1 sigma on the detected endpoint
    # Gate the endpoint term on the model's own PREDICTED tip visibility.
    # The detector reports the end of the bright run, which is the tip only
    # while the tip is inside the slab; once the shaft has left the slice the
    # visible end is roughly the plane crossing and the endpoint becomes a
    # confidently wrong measurement of the tip (exp3's `exit_cv` has the tip
    # out of plane in 22 of 50 frames).  F3 makes the in-plane mass an exactly
    # computed quantity rather than a heuristic confidence, so the gate is
    # geometry rather than a tuned prior -- but see F3b: the prediction is a
    # 20% underestimate at steep insertion, so the gate is least trustworthy
    # exactly where the study most needs it.  `vis_floor` caps how far the
    # measurement can be de-weighted.
    gate_endpoint: bool = False
    vis_floor: float = 0.1
    # Re-estimate the velocity w = a d_hat + v_perp from the sequence of
    # per-frame tips.  A re-anchored frame has zero data gradient in
    # (a, v_perp), so without this they keep their bootstrap values.  With it,
    # after each frame w is the least-squares slope of the last `vel_window`
    # tip estimates against time, split along and across the current d_hat.
    # Off by default so that results obtained without it stay reproducible.
    estimate_velocity: bool = False
    vel_window: int = 8
    vel_min_frames: int = 4
    # Use a frame for the velocity only if the model's predicted visibility of
    # the tip is at least this.  Once the tip has left the slab its per-frame
    # estimate stalls at the visible end of the shaft, and a velocity fitted
    # to stalled tips collapses; below the threshold the last velocity is kept.
    vel_vis_min: float = 0.0
    verbose: bool = False


def propagate(state: NeedleState, t: float) -> NeedleState:
    """Constant-velocity prediction: re-anchor the state at time t.

    Re-anchoring every frame is not cosmetic -- see the conditioning note in
    geometry.py: a primitive anchored once with a wide temporal window loses
    the shaft length to cancellation in the sigma_ab channel.
    """
    tip = state.tip_at(t)
    return replace(state, tip=tip, t_anchor=torch.as_tensor(t, dtype=tip.dtype))


def velocity_from_tips(times, tips, d_hat):
    """Least-squares constant velocity through (times, tips) -> (a, v_perp).

    times (W,), tips (W, 3).  The slope of the fitted line is w; a is its
    component along d_hat and v_perp the remainder.
    """
    t = torch.as_tensor(times, dtype=tips.dtype)
    tc = t - t.mean()
    w = (tc.unsqueeze(-1) * (tips - tips.mean(0))).sum(0) / (tc * tc).sum()
    a = (w * d_hat).sum()
    return a, w - a * d_hat


def tip_error_components(tip: Tensor, tip_gt: Tensor, dir_gt: Tensor):
    """Tip error modulo the reflection across the imaging plane z = 0.

    The rendered frame does not distinguish a state from its mirror image, so
    an estimate is scored on whichever of `tip` and its mirror image is nearer
    to the truth, and the components are those of that same error vector.
    Returns `(total, axial, transverse, elevational)` in the units of `tip`:
    axial along `dir_gt`, transverse the in-plane part of the remainder,
    elevational the z component.
    """
    mir = torch.tensor([1.0, 1.0, -1.0], dtype=tip.dtype)
    e, e_m = tip - tip_gt, tip * mir - tip_gt
    if float(e_m.norm()) < float(e.norm()):
        e = e_m
    a = float((e * dir_gt).sum())
    return (float(e.norm()), abs(a),
            float((e - a * dir_gt)[:2].norm()), abs(float(e[2])))


def _nll(pred, obs, kind, mask=None):
    """TOTAL (summed) negative log-likelihood, so the data term scales with the
    number of pixels and the priors below are genuine priors."""
    if kind == "rayleigh":
        s = (pred + 0.02) / math.sqrt(math.pi / 2.0)
        px = 2.0 * torch.log(s) + obs ** 2 / (2.0 * s ** 2)
    else:
        px = 0.5 * (pred - obs) ** 2 / 0.25 ** 2
    return px.sum() if mask is None else (px * mask).sum()


def fit_frame(state0: NeedleState, obs: Tensor, t: float, probe: us.Probe,
              cfg: TrackerConfig, free_dir: bool = True,
              background: Tensor | None = None,
              endpoint_2d: Tensor | None = None):
    """One frame of MAP estimation, warm-started from the propagated state.

    `background` is the tissue echo estimated from pre-insertion frames.  It is
    not optional in practice: without it every bright tissue interface is an
    unexplained observation and the speckle likelihood will happily drag the
    needle onto it (measured in experiments/exp3).
    """
    pred0 = propagate(state0, t)

    d = pred0.d_hat.clone().requires_grad_(True)
    v = pred0.v_perp.clone().requires_grad_(True)
    a = pred0.a.clone().reshape(()).requires_grad_(True)
    tip = pred0.tip.clone().requires_grad_(True)
    amp = pred0.log_amp.clone().reshape(()).requires_grad_(True)

    d0, v0, a0, tip0, amp0 = (x.detach().clone() for x in (d, v, a, tip, amp))

    groups = [dict(params=[v], lr=cfg.lr_vel), dict(params=[a], lr=cfg.lr_vel),
              dict(params=[tip], lr=cfg.lr_pos)]
    if cfg.free_amp:
        groups.append(dict(params=[amp], lr=cfg.lr_amp))
    if free_dir:
        groups.insert(0, dict(params=[d], lr=cfg.lr_dir))
    opt = torch.optim.Adam(groups)

    # ROI.  Two separate things, deliberately kept separate:
    #   * `mask` restricts WHICH pixels enter the summed NLL -- a change to the
    #     loss, so it moves the estimates and has to be validated for accuracy;
    #   * the crop below restricts WHICH pixels get RENDERED.  Because the mask
    #     is exactly zero outside its own bounding box, cropping to that box and
    #     applying the same mask gives a bit-identical loss.  So the crop is a
    #     pure speedup with no accuracy question attached to it at all.
    mask = None
    grid = None
    obs_f, bg_f = obs, background
    if cfg.roi_mm > 0:
        mask = _roi_mask(pred0, probe, cfg.roi_mm)
        box = _mask_box(mask)
        if box is not None:
            r0, r1, c0, c1 = box
            grid = probe.pixel_grid()[r0:r1, c0:c1]
            mask = mask[r0:r1, c0:c1]
            obs_f = obs[r0:r1, c0:c1]
            bg_f = None if background is None else background[r0:r1, c0:c1]

    # Axial unit vector for the endpoint term, taken from the PREDICTED state
    # and held fixed for the frame.  Detaching it keeps the term a clean 1-D
    # observation on the tip's position along the shaft: it must not push on the
    # direction estimate, which is the stiffest and best-determined thing the
    # geometry has (exp6.1) and needs no help from the detector.
    axial2 = None
    if cfg.use_endpoint and endpoint_2d is not None:
        a2 = pred0.d_hat[:2].detach()
        n2 = a2.norm()
        # A shaft seen end-on has no in-plane direction and hence no axial
        # coordinate to measure; skip rather than divide by ~0.
        if float(n2) > 1e-3:
            axial2 = a2 / n2
            endpoint_2d = torch.as_tensor(endpoint_2d, dtype=tip.dtype)
    sig_ep = cfg.sig_endpoint
    if axial2 is not None and cfg.gate_endpoint:
        vis_tip = tip_visibility(pred0, t, probe, cfg.n_seg)
        sig_ep = cfg.sig_endpoint / max(vis_tip, cfg.vis_floor)

    hist = []
    for it in range(cfg.iters):
        opt.zero_grad()
        st = replace(pred0, d_hat=d / d.norm(), v_perp=v, a=a, tip=tip, log_amp=amp)
        img = us.render(st, t, probe, n_seg=cfg.n_seg, grid=grid,
                        direct=cfg.direct_conditioning)
        if bg_f is not None:
            img = us.compose(img, bg_f)
        data = _nll(img, obs_f, cfg.likelihood, mask)

        dn = d / d.norm()
        prior = (0.5 * (1.0 - (dn * d0).sum().clamp(-1, 1) ** 2) / cfg.sig_dir ** 2
                 + 0.5 * ((tip - tip0) ** 2).sum() / cfg.sig_tip ** 2
                 + 0.5 * (a - a0) ** 2 / cfg.sig_a ** 2
                 + 0.5 * ((v - v0) ** 2).sum() / cfg.sig_v ** 2
                 + 0.5 * (amp - amp0) ** 2 / cfg.sig_amp ** 2)
        if axial2 is not None:
            axial_resid = ((tip[:2] - endpoint_2d) * axial2).sum()
            prior = prior + 0.5 * axial_resid ** 2 / sig_ep ** 2
        loss = data + prior
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if cfg.verbose and it % 30 == 0:
            print(f"    it{it:3d} loss={float(loss):11.2f} data={float(data):11.2f} "
                  f"prior={float(prior):8.3f}")

    st = replace(pred0, d_hat=(d / d.norm()).detach(), v_perp=v.detach(),
                 a=a.detach(), tip=tip.detach(), log_amp=amp.detach())
    with torch.no_grad():
        img = us.render(st, t, probe, n_seg=cfg.n_seg, grid=grid,
                        direct=cfg.direct_conditioning)
        if bg_f is not None:
            img = us.compose(img, bg_f)
        data = float(_nll(img, obs_f, cfg.likelihood, mask))
    return st, dict(loss_hist=hist, data_nll=data, n_px=int(obs.numel()),
                    n_px_rendered=int(obs_f.numel()))


def _mask_box(mask: Tensor):
    """(r0, r1, c0, c1) bounding box of the nonzero entries, or None if empty.

    Empty happens when the predicted shaft has left the frame entirely; the
    caller then falls back to the full grid rather than rendering nothing.
    """
    rows = torch.nonzero(mask.any(dim=1), as_tuple=False).flatten()
    cols = torch.nonzero(mask.any(dim=0), as_tuple=False).flatten()
    if rows.numel() == 0 or cols.numel() == 0:
        return None
    return (int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1)


def _roi_mask(state: NeedleState, probe: us.Probe, roi_mm: float) -> Tensor:
    """1 within roi_mm of the predicted shaft's in-plane projection."""
    grid = probe.pixel_grid()
    tip2 = torch.stack([state.tip[0], state.tip[1]])
    d2 = torch.stack([state.d_hat[0], state.d_hat[1]])
    d2 = d2 / d2.norm().clamp_min(1e-9)
    w = grid - tip2
    s = (w * d2).sum(-1).clamp(-float(state.length) - roi_mm, roi_mm)
    perp = w - s.unsqueeze(-1) * d2
    return (perp.norm(dim=-1) < roi_mm).to(grid.dtype)


def tip_visibility(state: NeedleState, t: float, probe: us.Probe,
                   n_seg: int = 24) -> float:
    """Predicted in-plane mass of the TIP-most sub-primitive.

    `visibility_report` returns `vis_mean`, an average over the whole shaft.
    That is the wrong quantity for weighting an endpoint measurement: the
    mid-shaft can be bright while the tip is well out of the slab, which is
    precisely the `oblique` case.  Sub-segments are laid out from the tip
    backwards (`to_gaussian_params`: offs = -frac * length, frac increasing),
    so index 0 is the tip.
    """
    mu3, S3, _, _ = state.condition_on_time(t, n_seg=n_seg)
    d = state.d_hat / state.d_hat.norm()
    S3 = sl.lift_by_radius(S3, d.unsqueeze(0).expand(mu3.shape[0], 3), state.radius)
    ps = sl.condition_on_plane(mu3, S3, probe.n_hat, 0.0, probe.u1, probe.u2,
                               sigma_elev=probe.sigma_elev)
    return float(ps.vis[0])


def visibility_report(state: NeedleState, t: float, probe: us.Probe,
                      n_seg: int = 24) -> dict:
    """Per-frame outputs derived from the 3-D pose, which a 2-D detector lacks."""
    mu3, S3, _, _ = state.condition_on_time(t, n_seg=n_seg)
    d = state.d_hat / state.d_hat.norm()
    S3 = sl.lift_by_radius(S3, d.unsqueeze(0).expand(mu3.shape[0], 3), state.radius)
    ps = sl.condition_on_plane(mu3, S3, probe.n_hat, 0.0, probe.u1, probe.u2,
                               sigma_elev=probe.sigma_elev)
    mass = sl.slab_mass(mu3, S3, probe.n_hat, 0.0, 2.0 * probe.sigma_elev)
    t_re, rate = sl.plane_crossing_times(state, probe.n_hat, 0.0, t_now=t)
    R = float(us.specular_response(d, probe.beam, probe.kappa_spec))
    return dict(vis_mean=float(ps.vis.mean()), slab_mass=float(mass.mean()),
                out_of_plane_mm=float(ps.resid.mean()),
                specular=R, t_reentry=t_re, elev_rate=float(rate),
                tip=state.tip_at(t).tolist(), d_hat=d.tolist(),
                a=float(state.a), v_perp=state.v_perp.tolist())


# Finite-difference steps, per coordinate, in that coordinate's own units.
# A single step size does not work: the direction coordinates are components of
# a unit vector and the tip is in millimetres, and the tip curvature is not
# resolved until the step is ~0.05 mm (below that the second difference is
# dominated by the amax seam between neighbouring sub-primitives).
FD_STEPS = torch.tensor([5e-3, 5e-3, 5e-3,      # d_hat
                         0.2, 0.2, 0.2,          # v_perp, mm/s
                         0.2,                    # a, mm/s
                         0.05, 0.05, 0.05,       # tip, mm
                         0.02], dtype=torch.float64)   # log_amp

STATE_LABELS = ["d_x", "d_y", "d_z", "v_x", "v_y", "v_z", "a",
                "tip_x", "tip_y", "tip_z", "log_amp"]


def observed_information(state: NeedleState, obs: Tensor, t: float,
                         probe: us.Probe, cfg: TrackerConfig,
                         background: Tensor | None = None,
                         steps: Tensor | None = None) -> Tensor:
    """Hessian of the data NLL at `state`, by central finite differences.

    Returned in the natural units of each coordinate (so entry [i, j] is
    d^2 NLL / dz_i dz_j).  This is the observed information matrix: large
    eigenvalues are stiff, well-determined directions; near-zero eigenvalues
    are directions the image says nothing about.
    """
    steps = FD_STEPS if steps is None else steps
    z0 = state.pack().detach()

    def f(z):
        st = NeedleState.unpack(z, state)
        img = us.render(st, t, probe, n_seg=cfg.n_seg)
        if background is not None:
            img = us.compose(img, background)
        return _nll(img, obs, cfg.likelihood)

    n = z0.numel()
    H = torch.zeros(n, n, dtype=z0.dtype)
    for i in range(n):
        for j in range(i, n):
            ei = torch.zeros(n, dtype=z0.dtype); ei[i] = steps[i]
            ej = torch.zeros(n, dtype=z0.dtype); ej[j] = steps[j]
            H[i, j] = H[j, i] = (f(z0 + ei + ej) - f(z0 + ei - ej)
                                 - f(z0 - ei + ej) + f(z0 - ei - ej)
                                 ) / (4 * steps[i] * steps[j])
    return 0.5 * (H + H.T)


def laplace_covariance(state: NeedleState, obs: Tensor, t: float,
                       probe: us.Probe, cfg: TrackerConfig,
                       background: Tensor | None = None,
                       ridge: float = 1e-3):
    """Posterior covariance from the Laplace approximation, plus its spectrum.

    Returns (cov, evals, evecs) with the eigenpairs of the INFORMATION matrix,
    smallest first.

    A WARNING THAT BELONGS WITH EVERY NUMBER THIS PRODUCES (measured in exp6):
    the data term treats all ~43k pixels as independent, but B-mode speckle is
    correlated over the point-spread function, so the likelihood over-counts
    the evidence by roughly the number of pixels per resolution cell.  Absolute
    standard deviations from this are therefore far too small -- two orders of
    magnitude too small against the empirical error spread.  What the matrix
    does report faithfully is the SHAPE of the posterior: which directions are
    stiff, which are soft, and how that changes as motion accumulates.  Use the
    eigenvectors and the condition number; do not quote the diagonal as an
    error bar.
    """
    H = observed_information(state, obs, t, probe, cfg, background)
    evals, evecs = torch.linalg.eigh(H)
    scale = max(float(evals.abs().max()), 1e-12)
    cov = (evecs * (1.0 / evals.clamp_min(ridge * scale))) @ evecs.T
    return cov, evals, evecs


def _gauss_blur(img: Tensor, sigma_px: float) -> Tensor:
    r = max(1, int(3 * sigma_px))
    k = torch.arange(-r, r + 1, dtype=img.dtype)
    k = torch.exp(-0.5 * (k / sigma_px) ** 2); k = k / k.sum()
    x = img[None, None]
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))
    x = torch.nn.functional.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
    return x[0, 0]


def initialise_from_frame(obs: Tensor, background: Tensor, probe: us.Probe,
                          seq_length: float, radius: float, *,
                          top_frac: float = 0.02, band_mm: float = 1.2,
                          n_ransac: int = 400, seed: int = 0,
                          z_break: float = 0.4,
                          azim_break_deg: float = 2.0) -> NeedleState:
    """Bootstrap from a single frame with a plain 2-D line detector.

    Background-subtract, blur to the needle width, keep the brightest
    `top_frac` of pixels, RANSAC a 2-D line through them, and put the tip at
    the far (lateral +x) end of the inlier run.  Deliberately a WEAK detector:
    the study is about what the geometry adds on top of a 2-D detection, so
    the initialisation must not smuggle in the answer.

    SYMMETRY BREAKING (`z_break`, `azim_break_deg`).  A 2-D detector can say
    nothing about the elevational coordinates, so the natural initialisation is
    z = 0, d_z = 0.  That initialisation is unusable, and for a structural
    reason measured in exp7: the B-mode forward model is EXACTLY invariant under
    reflection about the imaging plane, so the configuration (z = 0, d_z = 0) is
    a critical point of the likelihood in both elevational coordinates and
    gradient descent started there never leaves it.  We therefore start slightly
    off-plane.  The SIGN of the offset is arbitrary and stays arbitrary: the
    reflected pose fits every frame equally well, forever.  Report |z|, and
    treat the side of the plane as unknown unless something outside the image
    (a needle guide, a steered or biplane acquisition) supplies it.
    """
    gen = torch.Generator().manual_seed(seed)
    resid = _gauss_blur((obs - background).clamp_min(0.0),
                        max(1.0, 0.4 / probe.mm_per_px))
    thr = torch.quantile(resid.flatten(), 1.0 - top_frac)
    ys, xs = torch.where(resid >= thr)
    grid = probe.pixel_grid()
    pts = grid[ys, xs]                                     # (M, 2) mm
    w = resid[ys, xs]

    best, best_n = None, -1
    M = pts.shape[0]
    for _ in range(n_ransac):
        i, j = torch.randint(0, M, (2,), generator=gen).tolist()
        u = pts[j] - pts[i]
        n = float(u.norm())
        if n < 8.0:                                        # need a long baseline
            continue
        u = u / n
        perp = torch.stack([-u[1], u[0]])
        dist = ((pts - pts[i]) * perp).sum(-1).abs()
        inl = dist < band_mm
        score = float(w[inl].sum())
        if score > best_n:
            best_n, best = score, inl

    sel = pts[best]
    ws = w[best]
    best_pixels = (ys[best], xs[best])
    c = (sel * ws.unsqueeze(-1)).sum(0) / ws.sum()
    X = (sel - c) * ws.unsqueeze(-1).sqrt()
    _, _, Vh = torch.linalg.svd(X, full_matrices=False)
    u = Vh[0]
    if u[0] < 0:
        u = -u                                             # tip-wards = +x
    # Tip = far end of the CONTIGUOUS bright run through the centroid.  Without
    # the contiguity cut a single clutter pixel collinear with the shaft drags
    # the tip tens of millimetres, and the axial likelihood is far too flat to
    # pull it back (measured: axial curvature is ~40x weaker than lateral).
    proj = torch.sort((sel - c) @ u).values
    gap_mm = 2.0
    hi = proj[proj >= 0]
    end = hi[-1] if len(hi) else torch.zeros((), dtype=proj.dtype)
    for k in range(len(hi) - 1):
        if hi[k + 1] - hi[k] > gap_mm:
            end = hi[k]
            break
    tip2 = c + end * u
    az = math.radians(azim_break_deg)
    d = torch.tensor([u[0] * math.cos(az), u[1] * math.cos(az), math.sin(az)],
                     dtype=obs.dtype)
    tip = torch.tensor([tip2[0], tip2[1], z_break], dtype=obs.dtype)

    # Amplitude calibration, from the physics rather than from the optimizer.
    # The detected ridge is in-plane (visibility ~ 1) and its inclination to the
    # beam is measured, so the observed peak is amp * specular(psi) and the
    # amplitude follows.  exp7.3 shows why this cannot be left free.
    R = float(us.specular_response(d, probe.beam, probe.kappa_spec))
    # Invert the B-mode composition before reading the peak off: the observed
    # residual is  needle * (1 - background), not the needle echo itself.
    unmix = _gauss_blur(((obs - background)
                         / (1.0 - background).clamp_min(0.05)).clamp(0.0, 1.0),
                        max(1.0, 0.4 / probe.mm_per_px))
    peak = float(torch.quantile(unmix[best_pixels[0], best_pixels[1]], 0.98))
    amp0 = min(max(peak / max(R, 1e-3), 0.05), 0.98)
    return NeedleState.make(d_hat=d, tip=tip, a=8.0, v_perp=(0., 0., 0.),
                            t_anchor=0.0, length=seq_length, radius=radius,
                            log_amp=math.log(amp0))


def track(seq, cfg: TrackerConfig | None = None, *,
          init: NeedleState | None = None, use_background: bool = True,
          verbose: bool = True, endpoints: Tensor | None = None):
    """Track a whole sequence.  Returns per-frame states, reports and errors.

    `endpoints` is an optional (T, 2) array of per-frame 2-D tip detections,
    used only when `cfg.use_endpoint`.  It is passed in rather than computed
    here so that the fused run and the detector baseline consume the SAME
    detections: any difference between them is then attributable to the
    geometry and not to two runs of a randomised detector.
    """
    cfg = cfg or TrackerConfig()
    probe = seq.probe
    bg = seq.pre_frames.mean(0) if use_background else None
    if init is None:
        init = initialise_from_frame(seq.frames[0], bg if bg is not None
                                     else torch.zeros_like(seq.frames[0]),
                                     probe, float(seq.meta["length"]),
                                     float(seq.meta["radius"]))
        init = replace(init, t_anchor=torch.as_tensor(float(seq.times[0]),
                                                      dtype=init.tip.dtype))
    # ---- amplitude calibration ------------------------------------------- #
    # exp7.3: with the amplitude free it is degenerate with the out-of-plane
    # offset for a shaft parallel to the imaging plane.  So it is fitted ONCE,
    # on the bootstrap frame where the detector has just asserted the shaft is
    # in the plane, and then held fixed.  Clinically this is a calibration
    # against a known gauge and known machine gain; here it is done from the
    # data, with no ground truth.  Measured accuracy of that fit: 0.89 vs a
    # true 0.92 on `oblique` (shaft in the plane at bootstrap), but 0.43 on
    # `exit_cv`, which starts 0.9 mm out -- the missing visibility is absorbed
    # into the gain.  So it needs a bootstrap frame with the shaft in plane.
    cal_source = "free"
    if cfg.amp_calibrated is not None:
        init = replace(init, log_amp=torch.as_tensor(
            math.log(cfg.amp_calibrated), dtype=init.tip.dtype))
        cal_source = "offline"
    elif not cfg.free_amp:
        # Fallback: fit the amplitude once on the bootstrap frame, then freeze.
        # Works when the shaft is in the plane at bootstrap; when it is not
        # (regime `exit_cv` starts 0.9 mm out) it absorbs the missing
        # visibility into the gain and reads ~4x low.  Measured in exp3.
        cal_cfg = replace(cfg, free_amp=True, iters=max(cfg.iters, 60))
        st_cal, _ = fit_frame(init, seq.frames[0], float(seq.times[0]), probe,
                              cal_cfg, background=bg)
        init = replace(init, log_amp=st_cal.log_amp)
        cal_source = "bootstrap"

    st = init
    hist_t, hist_tip = [], []
    out = dict(states=[], reports=[], times=[], wall=[], data_nll=[],
               tip_err=[], dir_err_deg=[], init=init,
               calibrated_amp=float(torch.exp(init.log_amp)),
               amp_source=cal_source)
    for i, t in enumerate(seq.times.tolist()):
        t0 = time.perf_counter()
        ep = None if endpoints is None else endpoints[i]
        st, info = fit_frame(st, seq.frames[i], t, probe, cfg, background=bg,
                             endpoint_2d=ep)
        wall = time.perf_counter() - t0
        if cfg.estimate_velocity and (
                cfg.vel_vis_min <= 0.0
                or tip_visibility(st, t, probe, cfg.n_seg) >= cfg.vel_vis_min):
            hist_t.append(t); hist_tip.append(st.tip.detach().clone())
            if len(hist_t) >= cfg.vel_min_frames:
                a_new, v_new = velocity_from_tips(
                    hist_t[-cfg.vel_window:],
                    torch.stack(hist_tip[-cfg.vel_window:]), st.d_hat)
                st = replace(st, a=a_new, v_perp=v_new)
        est = st.tip_at(t)
        mirror = est * torch.tensor([1., 1., -1.], dtype=est.dtype)
        # The forward model is invariant under reflection about the imaging
        # plane (exp7), so the pose is only ever determined up to that
        # reflection.  Scoring against the better of the two is the honest
        # metric; scoring against one branch measures a coin flip.
        tip_err = float(min((est - seq.tip_gt[i]).norm(),
                            (mirror - seq.tip_gt[i]).norm()))
        dm = st.d_hat * torch.tensor([1., 1., -1.], dtype=est.dtype)
        cosang = max(abs(float((st.d_hat * seq.dir_gt[i]).sum())),
                     abs(float((dm * seq.dir_gt[i]).sum())))
        out["states"].append(st)
        out["reports"].append(visibility_report(st, t, probe, cfg.n_seg))
        out["times"].append(t); out["wall"].append(wall)
        out["data_nll"].append(info["data_nll"])
        out["tip_err"].append(tip_err)
        out["dir_err_deg"].append(math.degrees(math.acos(min(1.0, cosang))))
        if verbose and i % 10 == 0:
            print(f"  frame {i:3d} t={t:5.2f}s  tip err={tip_err:6.2f} mm  "
                  f"dir err={out['dir_err_deg'][-1]:5.2f} deg  ({wall*1e3:5.0f} ms)")
    return out

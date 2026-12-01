"""Assertions for the claims this study rests on.

Run:  PYTHONPATH=. .venv/bin/python -m pytest tests -q
"""
import math
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
torch.set_default_dtype(torch.float64)

from gr24_needle.geometry import (NeedleState, sigma_k_from_chart,
                                  chart_from_sigma_k)
from gr24_needle import slice as sl, ultrasound as us, simulate as sim
from gr24_needle import tracker as tk


def _rand_state(g, sigma_t=5.0):
    d = torch.randn(3, generator=g); d = d / d.norm()
    v = torch.randn(3, generator=g) * 2.0
    return NeedleState.make(d_hat=d, tip=torch.randn(3, generator=g) * 10,
                            a=float(torch.randn(1, generator=g) * 8),
                            v_perp=v, t_anchor=float(torch.rand(1, generator=g)),
                            length=30.0, radius=0.35, sigma_t=sigma_t)


def test_chart_is_a_bijection():
    g = torch.Generator().manual_seed(0)
    for _ in range(200):
        sL = float(torch.rand(1, generator=g)) * 5 + 0.1
        st_ = float(torch.rand(1, generator=g)) * 5 + 0.1
        a = float(torch.randn(1, generator=g)) * 10
        lam = torch.rand(1, generator=g).squeeze() * 0.9 + 0.1
        L = sigma_k_from_chart(torch.tensor(sL), torch.tensor(st_),
                               torch.tensor(a), lam)
        Sk = L @ L.T
        assert float(torch.linalg.eigvalsh(Sk)[0]) > 0        # SPD
        b = chart_from_sigma_k(Sk, lam)
        assert abs(float(b[0]) - sL) < 1e-8
        assert abs(float(b[1]) - st_) < 1e-8
        assert abs(float(b[2]) - a) < 1e-6


def test_time_slice_is_rank_one_along_d():
    g = torch.Generator().manual_seed(1)
    for _ in range(50):
        st = _rand_state(g)
        _, S, _, _ = st.condition_on_time(0.3, n_seg=1)
        ev, evec = torch.linalg.eigh(S[0])
        assert float(ev[1] / ev[2]) < 1e-10                   # rank 1
        assert abs(float((evec[:, -1] * st.d_hat).sum())) > 1 - 1e-8


def test_drift_splits_into_axial_and_transverse():
    """Axial insertion IS representable: the drift has an axial component."""
    g = torch.Generator().manual_seed(2)
    for _ in range(50):
        st = _rand_state(g)
        m0, _, _, _ = st.condition_on_time(0.0, n_seg=1)
        m1, _, _, _ = st.condition_on_time(1.0, n_seg=1)
        drift = (m1 - m0)[0]
        want = st.a * st.d_hat + st.v_perp
        assert float((drift - want).norm()) < 1e-9


def test_direct_slice_matches_the_library_at_the_anchor():
    """F16: the Gr(2,4) round trip is a reparameterisation at dt = 0.

    `condition_on_time_direct` writes the conditioned mean and covariance from
    F1's closed form and skips dv_to_pq -> compute_derived -> condition_on_time.
    The tracker re-anchors every frame and only evaluates at the anchor time,
    so that is where the two paths are asserted equal; away from it the
    library's temporal weight w_t differs and they are not interchangeable.
    """
    g = torch.Generator().manual_seed(16)
    worst = 0.0
    for _ in range(300):
        st = _rand_state(g)
        t0 = float(st.t_anchor)
        m_lib, S_lib, w_lib, a_lib = st.condition_on_time(t0, n_seg=15)
        m_dir, S_dir, w_dir, a_dir = st.condition_on_time_direct(t0, n_seg=15)
        assert float((m_lib - m_dir).abs().max()) < 1e-9        # the mean
        assert float((w_lib - w_dir).abs().max()) == 0.0        # w_t = 1 at dt = 0
        assert float((a_lib - a_dir).abs().max()) == 0.0        # the amplitude
        worst = max(worst, float((S_lib - S_dir).abs().max()))
    # the library path forms s_aa - s_ab^2/s_bb (F6); the direct path never does
    assert worst < 1e-10, worst


def test_tip_at_matches_the_rendered_geometry():
    st = NeedleState.make(d_hat=[0.951, 0.309, 0.], tip=[1., 12., .5], a=9.,
                          v_perp=[0., 0., .4], t_anchor=0.2, length=30.)
    mu3, _, _, _ = st.condition_on_time(1.7, n_seg=64)
    # the leading sub-primitive sits half a spacing behind the tip
    lead = mu3[0] + (30.0 / 128.0) * st.d_hat
    assert float((lead - st.tip_at(1.7)).norm()) < 1e-9


def test_plane_conditioning_matches_monte_carlo():
    d = torch.tensor([[0.9, 0.3, 0.316]]); d = d / d.norm()
    mu3 = torch.tensor([[1.0, 12.0, 0.9]])
    S = sl.lift_by_radius(4.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)), d,
                          torch.tensor(0.35))
    n = torch.tensor([0., 0., 1.])
    u1 = torch.tensor([1., 0., 0.]); u2 = torch.tensor([0., 1., 0.])
    ps = sl.condition_on_plane(mu3, S, n, 0.0, u1, u2)
    g = torch.Generator().manual_seed(3)
    L = torch.linalg.cholesky(S[0])
    X = mu3[0] + torch.randn(1_500_000, 3, generator=g) @ L.T
    m = X[:, 2].abs() < 0.02
    Xs = X[m][:, :2]
    assert float((ps.mu2[0] - Xs.mean(0)).abs().max()) < 0.05
    assert float((ps.cov2[0] - torch.cov(Xs.T)).abs().max()) < 0.05


def test_raw_needle_makes_the_plane_conditioning_singular():
    """The plane conditioning is singular on the raw primitive; the lift is a prerequisite."""
    d = torch.tensor([[1.0, 0.0, 0.0]])
    S_raw = 25.0 * (d.unsqueeze(-1) * d.unsqueeze(-2))
    n = torch.tensor([0., 0., 1.])
    u1 = torch.tensor([1., 0., 0.]); u2 = torch.tensor([0., 1., 0.])
    off = sl.condition_on_plane(torch.tensor([[0., 12., 0.5]]), S_raw, n, 0.,
                                u1, u2)
    assert float(off.vis) == 0.0                # a delta function
    S = sl.lift_by_radius(S_raw, d, torch.tensor(0.35))
    on = sl.condition_on_plane(torch.tensor([[0., 12., 0.5]]), S, n, 0., u1, u2)
    assert 0.2 < float(on.vis) < 0.6            # a usable visibility


def test_visibility_is_exactly_the_rendered_brightness():
    """The in-plane mass is not a proxy for visibility -- it IS the brightness."""
    probe = us.Probe()
    for z in (0.0, 0.4, 0.9):
        st = NeedleState.make(d_hat=[0.951, 0.309, 0.], tip=[2., 12., z],
                              a=10., t_anchor=0., length=32., radius=0.35,
                              log_amp=math.log(0.92))
        mu3, S3, _, _ = st.condition_on_time(0.0, n_seg=24)
        dd = st.d_hat.unsqueeze(0).expand(mu3.shape[0], 3)
        S3 = sl.lift_by_radius(S3, dd, st.radius)
        ps = sl.condition_on_plane(mu3, S3, probe.n_hat, 0.0, probe.u1,
                                   probe.u2, sigma_elev=probe.sigma_elev)
        R = float(us.specular_response(st.d_hat, probe.beam, probe.kappa_spec))
        pred = 0.92 * R * float(ps.vis.max())
        got = float(us.render(st, 0.0, probe, n_seg=24).max())
        assert abs(pred - got) < 2e-3, (z, pred, got)


def test_model_render_agrees_with_the_simulator_on_a_straight_shaft():
    probe = us.Probe(); K = 32
    st = NeedleState.make(d_hat=[0.94, 0.33, 0.0], tip=[0., 14., 0.], a=12.0,
                          t_anchor=0.0, length=32.0, radius=0.35,
                          log_amp=math.log(0.92))
    a = us.render(st, 0.0, probe, n_seg=K)
    offs = (torch.arange(K, dtype=torch.float64) + 0.5) / K * 32.0
    pts = st.tip - offs.unsqueeze(-1) * st.d_hat
    b = us.render_centreline(pts, st.d_hat.unsqueeze(0).expand(K, 3),
                             32.0 / (2 * K), 0.35, 0.92, probe)
    assert float((a - b).abs().max()) < 1e-9


def test_a_single_primitive_cannot_re_enter_the_plane():
    """Out-and-back is outside the model class -- see exp2."""
    g = torch.Generator().manual_seed(5)
    for _ in range(300):
        st = _rand_state(g)
        zs = torch.stack([st.tip_at(float(t))[2]
                          for t in torch.linspace(0, 5, 120)])
        assert int((zs.sign().diff().abs() > 0).sum()) <= 1


def test_tracker_recovers_a_perturbed_pose():
    seq = sim.make_sequence("in_plane", n_frames=2, seed=1)
    bg = seq.pre_frames.mean(0)
    init = tk.initialise_from_frame(seq.frames[0], bg, seq.probe, 32.0, 0.35)
    assert float((init.tip - seq.tip_gt[0]).norm()) < 3.0
    st, _ = tk.fit_frame(init, seq.frames[0], 0.0, seq.probe,
                         tk.TrackerConfig(iters=40), background=bg)
    assert float((st.tip_at(0.0) - seq.tip_gt[0]).norm()) < 1.0


def test_forward_model_is_reflection_invariant():
    """F8: a B-mode frame cannot tell which side of the plane the needle is on.

    The single most consequential finding of the study, so it gets an
    assertion: mirroring the whole pose in the imaging plane leaves the image
    bit-identical, which is why the elevational half of the pose is only ever
    determined up to sign.
    """
    from dataclasses import replace
    probe = us.Probe()
    M = torch.tensor([1., 1., -1.], dtype=torch.float64)
    for az in (0.0, 4.5, 12.0, 30.0):
        for z in (0.0, 0.6, 1.4, 2.5):
            inc, a = math.radians(18.0), math.radians(az)
            d = torch.tensor([math.cos(inc) * math.cos(a), math.sin(inc),
                              math.cos(inc) * math.sin(a)], dtype=torch.float64)
            st = NeedleState.make(d_hat=d / d.norm(), tip=[0., 12., z], a=10.,
                                  t_anchor=0., length=32., radius=0.35,
                                  log_amp=math.log(0.92))
            img = us.render(st, 0.0, probe, n_seg=24)
            mir = us.render(replace(st, d_hat=st.d_hat * M, tip=st.tip * M),
                            0.0, probe, n_seg=24)
            assert float((img - mir).abs().max()) == 0.0, (az, z)


def test_symmetric_pose_is_a_critical_point():
    """F8, second half: the pose a 2-D detector reports is a stationary point
    of the likelihood in BOTH elevational coordinates, so a tracker started
    there cannot leave.  `initialise_from_frame` breaks the symmetry on purpose."""
    from dataclasses import replace
    probe = us.Probe()
    inc = math.radians(18.0)
    d = torch.tensor([math.cos(inc), math.sin(inc), 0.0], dtype=torch.float64)
    st = NeedleState.make(d_hat=d, tip=[0., 12., 0.], a=10., t_anchor=0.,
                          length=32., radius=0.35, log_amp=math.log(0.92))
    tip = st.tip.clone().requires_grad_(True)
    dv = st.d_hat.clone().requires_grad_(True)
    us.render(replace(st, tip=tip, d_hat=dv / dv.norm()), 0.0, probe,
              n_seg=24).sum().backward()
    assert float(tip.grad[2]) == 0.0
    assert float(dv.grad[2]) == 0.0
    # and it is NOT a critical point once the shaft is oblique
    d2 = torch.tensor([math.cos(inc) * math.cos(math.radians(4.5)),
                       math.sin(inc),
                       math.cos(inc) * math.sin(math.radians(4.5))],
                      dtype=torch.float64)
    st2 = NeedleState.make(d_hat=d2 / d2.norm(), tip=[0., 12., 0.], a=10.,
                           t_anchor=0., length=32., radius=0.35,
                           log_amp=math.log(0.92))
    tip2 = st2.tip.clone().requires_grad_(True)
    us.render(replace(st2, tip=tip2), 0.0, probe, n_seg=24).sum().backward()
    assert abs(float(tip2.grad[2])) > 1.0


def test_roi_crop_renders_exactly_the_same_pixels():
    """Cropping the render to the ROI box changes speed, not arithmetic.

    The loss is `(per_pixel * mask).sum()` with `mask` exactly zero outside its
    own bounding box, so rendering only that box and applying the same mask is
    the same sum -- up to float64 summation ORDER, which differs because the
    reduction runs over a different shape.  Both halves are asserted here: the
    rendered pixels must agree bit for bit, and the loss to a couple of ulps.
    """
    seq = sim.make_sequence("oblique", n_frames=2, seed=1)
    probe, bg = seq.probe, seq.pre_frames.mean(0)
    st = tk.initialise_from_frame(seq.frames[0], bg, probe,
                                  float(seq.meta["length"]),
                                  float(seq.meta["radius"]))
    obs = seq.frames[0]
    mask = tk._roi_mask(st, probe, 6.0)
    box = tk._mask_box(mask)
    assert box is not None
    r0, r1, c0, c1 = box

    # the box really does contain every contributing pixel
    assert float(mask.sum()) == float(mask[r0:r1, c0:c1].sum())

    full = us.compose(us.render(st, 0.0, probe, n_seg=20), bg)
    crop = us.compose(us.render(st, 0.0, probe, n_seg=20,
                                grid=probe.pixel_grid()[r0:r1, c0:c1]),
                      bg[r0:r1, c0:c1])
    assert torch.equal(full[r0:r1, c0:c1], crop)          # bit for bit

    nll_f = float(tk._nll(full, obs, "rayleigh", mask))
    nll_c = float(tk._nll(crop, obs[r0:r1, c0:c1], "rayleigh",
                          mask[r0:r1, c0:c1]))
    assert abs(nll_f - nll_c) <= 8.0 * math.ulp(abs(nll_f))


def test_mask_box_falls_back_when_the_shaft_leaves_the_frame():
    """An empty ROI must give None, so the caller renders the full grid rather
    than a zero-sized one."""
    assert tk._mask_box(torch.zeros(10, 12)) is None


def test_endpoint_fusion_constrains_only_the_axial_coordinate():
    """The endpoint term is a 1-D observation along the shaft, by construction.

    exp11 says the tracker's error is essentially all axial while transverse and
    elevational sit at 0.02-0.19 mm, so the detector's endpoint must be allowed
    to move the tip ALONG the shaft and must not be allowed to push the two
    directions the geometry is already good at.
    """
    seq = sim.make_sequence("oblique", n_frames=2, seed=1)
    probe, bg = seq.probe, seq.pre_frames.mean(0)
    st = tk.initialise_from_frame(seq.frames[0], bg, probe,
                                  float(seq.meta["length"]),
                                  float(seq.meta["radius"]))
    d2 = st.d_hat[:2] / st.d_hat[:2].norm()
    perp2 = torch.stack([-d2[1], d2[0]])

    # an endpoint displaced 3 mm along the shaft AND 3 mm across it
    ep = st.tip[:2] + 3.0 * d2 + 3.0 * perp2
    cfg = tk.TrackerConfig(iters=8, n_seg=8, roi_mm=6.0, use_endpoint=True,
                           sig_endpoint=0.25,
                           amp_calibrated=float(seq.meta["amp"]))
    fit, _ = tk.fit_frame(st, seq.frames[0], 0.0, probe, cfg,
                          background=bg, endpoint_2d=ep)
    base, _ = tk.fit_frame(st, seq.frames[0], 0.0, probe,
                           tk.replace(cfg, use_endpoint=False), background=bg)

    moved = fit.tip[:2] - base.tip[:2]
    along = float((moved * d2).sum())
    across = abs(float((moved * perp2).sum()))
    # it pulls along the shaft, towards the endpoint...
    assert along > 0.2, along
    # ...and barely at all across it, despite an equal 3 mm cross-shaft offset
    assert across < 0.25 * abs(along), (along, across)


def test_endpoint_is_ignored_when_the_flag_is_off():
    seq = sim.make_sequence("oblique", n_frames=2, seed=1)
    probe, bg = seq.probe, seq.pre_frames.mean(0)
    st = tk.initialise_from_frame(seq.frames[0], bg, probe,
                                  float(seq.meta["length"]),
                                  float(seq.meta["radius"]))
    cfg = tk.TrackerConfig(iters=6, n_seg=8, roi_mm=6.0, use_endpoint=False,
                           amp_calibrated=float(seq.meta["amp"]))
    a, _ = tk.fit_frame(st, seq.frames[0], 0.0, probe, cfg, background=bg)
    b, _ = tk.fit_frame(st, seq.frames[0], 0.0, probe, cfg, background=bg,
                        endpoint_2d=st.tip[:2] + 5.0)
    assert torch.equal(a.tip, b.tip)


# --------------------------------------------------------------------------- #
# 3c: the sweep machinery.  `overrides` and `summarise_sweep` carry the whole
# clinical sweep, and neither had an assertion.
# --------------------------------------------------------------------------- #

def test_overrides_change_the_pose_and_nothing_else():
    """`overrides` must reach the geometry, and must not touch the clutter.

    The sweep compares cells against each other at a fixed seed, so an
    override that also perturbed the speckle draw would confound every
    comparison in exp13 with a change of noise realisation.
    """
    base = sim.make_sequence("in_plane", n_frames=3, seed=1)
    steep = sim.make_sequence("in_plane", n_frames=3, seed=1,
                              overrides={"incl": 45.0})
    d0, d1 = base.dir_gt[0], steep.dir_gt[0]
    ang = math.degrees(math.acos(min(1.0, abs(float((d0 * d1).sum())))))
    assert ang > 20.0, ang                       # the pose actually moved
    assert torch.equal(base.pre_frames, steep.pre_frames)   # same tissue

    az = sim.make_sequence("in_plane", n_frames=3, seed=1,
                           overrides={"azim": 10.0})
    assert abs(float(az.dir_gt[0][2])) > abs(float(base.dir_gt[0][2]))


def test_unknown_override_is_rejected():
    with pytest.raises(ValueError, match="unknown regime override"):
        sim.make_sequence("in_plane", n_frames=2, seed=1,
                          overrides={"inclination": 30.0})


def test_summarise_sweep_groups_by_the_axes_that_varied():
    """The bug this replaces: `summarise` groups by (regime, method), so a
    sweep pinned to one regime collapsed all 50 grid cells into one number."""
    sys.path.insert(0, os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))
    from fanout import summarise, summarise_sweep

    rows = [dict(regime="in_plane", seed=s, method=m, incl=i, azim=a,
                 radius=0.35, sigma_elev=None, depth_mm=None, n=10, n_oop=0,
                 tip_med=float(a) + 0.1 * i + 0.01 * s, tip_p90=1.0,
                 tip_max=1.0, axial_med=0.1, trans_med=0.1, elev_med=0.1,
                 oop_med=float("nan"), oop_p90=float("nan"),
                 amp_est=float("nan"), wall_s=1.0)
            for i in (10.0, 40.0) for a in (0.0, 20.0)
            for s in (1, 2) for m in ("detector", "geometry")]
    rows.append(dict(error="RuntimeError: boom", regime="in_plane", seed=3,
                     method="geometry", incl=10.0, azim=0.0, radius=0.35))

    assert len(summarise(rows)) == 2                     # what went wrong
    su = summarise_sweep(rows)
    assert su["axes"] == ["incl", "azim"]                # radius did not vary
    assert su["n_rows"] == 16 and su["n_errors"] == 1    # the dead arm is counted
    assert len(su["cells"]) == 4
    assert set(su["marginal"]["azim"]) == {"0", "20"}
    # medians are taken across seeds inside a cell, not across the whole axis
    got = su["cells"]["incl=40/azim=20"]["geometry"]["tip_med"]
    assert abs(got["median"] - (20.0 + 4.0 + 0.015)) < 1e-9
    assert got["n_seeds"] == 2
    # the envelope reports the largest axis value still inside a tolerance
    assert su["envelope"]["azim"]["geometry"]["under_5mm"] == "0"


def test_velocity_from_tips_recovers_a_constant_velocity():
    """The velocity update of the tracker: a least-squares line through tips
    sampled from tip(t) = tip0 + t (a d_hat + v_perp) returns (a, v_perp)."""
    from gr24_needle import tracker as tk
    torch.manual_seed(0)
    d = torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64)
    v = torch.tensor([-0.4, 0.3, 1.5], dtype=torch.float64)       # v . d = 0
    a = 10.0
    t = torch.arange(8, dtype=torch.float64) * 0.05
    tips = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64) + t[:, None] * (a * d + v)
    a_hat, v_hat = tk.velocity_from_tips(t.tolist(), tips, d)
    assert abs(float(a_hat) - a) < 1e-10
    assert float((v_hat - v).norm()) < 1e-10


def test_tip_error_components_are_scored_modulo_the_reflection():
    """An estimate on the far side of the imaging plane is scored through its
    mirror image, and the components belong to the same error vector."""
    from gr24_needle import tracker as tk
    d = torch.tensor([0.6, 0.8, 0.0], dtype=torch.float64)
    gt = torch.tensor([5.0, 20.0, 2.0], dtype=torch.float64)
    e = 0.3 * d + torch.tensor([-0.08, 0.06, 0.1], dtype=torch.float64)
    for sign in (1.0, -1.0):                       # the estimate and its mirror
        tip = (gt + e) * torch.tensor([1.0, 1.0, sign], dtype=torch.float64)
        tot, ax, tr, el = tk.tip_error_components(tip, gt, d)
        assert abs(tot - float(e.norm())) < 1e-12
        assert abs(ax - 0.3) < 1e-12 and abs(tr - 0.1) < 1e-12
        assert abs(el - 0.1) < 1e-12

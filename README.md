# NeedleTracking: a needle tracker for 2-D ultrasound built on the Gr(2,4) moving-line primitive

Code, experiments and result files for the paper

> S. Dave and A. M. Berman, *Grassmannian Splatting 2: A Needle Tracker Based on
> Gr(2,4) Geometric Rendering*.

The paper itself is distributed separately and is not part of this repository.

The question is how far the geometry of the Gr(2,4) moving-line primitive
carries a needle tracker: the tracker is built on that geometry alone, and its
strengths and weaknesses are measured against a 2-D line detector.

A Gr(2,4) primitive is a Gaussian supported on an affine 2-plane in spacetime
`R^4 = (t, x, y, z)`. Its time slice is a straight line in `R^3` moving at
constant velocity, which is what a needle shaft is over a short window. This
repository

* represents a needle as one such primitive, in a chart `(sigma_L, sigma_t, a)`
  that exposes the axial insertion speed;
* renders the expected B-mode frame from a needle state by two Schur
  complements, first on time and then on the imaging plane;
* estimates the needle state by a per-frame maximum-a-posteriori fit of that
  rendering to the observed frames, with a RANSAC bootstrap, a
  constant-velocity prediction whose velocity is estimated from the sequence
  of tips, and an optional fusion with the endpoint of a 2-D line detector;
* evaluates the tracker on B-mode frames from a three-dimensional full-wave
  k-Wave simulation that shares nothing with the tracker's own forward model.

**All data here are synthetic.** No patient or phantom data were used, and none
of the accuracies below is a clinical accuracy.

## What the tracker does well, and where it fails

Median 3-D tip error in mm on the k-Wave frames, 50 frames per regime: the
median over three seeds of the per-run median, with the range over seeds.
`detector` is the 2-D line detector that the tracker uses for its bootstrap,
run on every frame; `geometry` is the tracker; `gated` is the tracker with the
detector's endpoint fused in where the model predicts a visible tip. The
regimes are described under Method.

| regime | `detector` | `geometry` | `gated` |
| --- | ---: | ---: | ---: |
| `in_plane` | 0.50 (0.46–0.51) | 0.62 (0.51–0.69) | 0.63 (0.53–0.70) |
| `oblique` | 0.97 (0.95–0.97) | 0.66 (0.65–0.71) | 0.66 (0.64–0.71) |
| `exit_cv` | 1.07 (1.06–1.08) | 0.67 (0.64–0.74) | 0.67 (0.63–0.71) |
| `dropout` | 5.53 (4.51–5.68) | 2.62 (1.63–6.80) | 2.59 (2.57–6.17) |
| `steep` | 0.88 (0.85–0.95) | 11.71 (8.81–12.68) | 5.62 (5.15–6.12) |
| `bevel` | 0.86 (0.69–0.86) | 0.71 (0.64–0.71) | 0.70 (0.63–0.70) |

**Strengths.**

* The model's visibility scalar predicts the brightness of the shaft as it
  leaves the plane (r = 0.69–0.99), and its specular law and point-spread
  widths are within the ranges measured on the k-Wave frames (F18).
* Where the tip leaves the slab the tip error is lower than the detector's: in
  every seed in `oblique` and `exit_cv`, and at the median in `dropout`.
* The 90th percentile of the tip error is lower than the detector's in five of
  the six regimes.
* The insertion speed and the in-plane transverse velocity are recovered from
  the image sequence (F19).
* The constant-velocity prediction carries the tip through 1.55 s in which the
  needle is not seen (`dropout`), provided the velocity is not updated from
  frames in which the tip is not visible (F19).

**Weaknesses.**

* At steep insertion the tracker loses the needle in every seed. The cause is
  a depth dependence of the brightness that the model lacks, acting through
  the bootstrap; deferring the bootstrap removes the failure (F18).
* When the needle stays in the plane the tracker is less accurate than the
  detector at the median, by 0.05–0.19 mm, because it estimates an elevational
  offset that the detector sets to zero.
* The elevational part of the velocity is poorly determined (F19), and the
  side of the imaging plane is not determined (F8).
* Beyond the plane crossing the tip is extrapolated, and the error on those
  frames is several millimetres (2.6–6.6 mm at the median).
* With the velocity estimated, the error in `dropout` varies between seeds by
  a factor of four.

**What the model fixes about every estimate.** A single plane crossing (F7);
the elevational pose modulo reflection, with the in-plane configuration a
critical point of the likelihood (F8); a velocity that enters only across
frames (F11); the distance from the plane only with a calibrated gain or an
oblique shaft (F9); and the tip beyond the crossing through a
`1/sin(azimuth)` lever (F14).

The findings behind these statements are F18 and F19 below. The sections
before them give the model and the tracker, and the last section of the
findings records checks on the tracker's own forward model, which are not
evidence of accuracy.

## The `grassmann-gr24` library

The geometry runs through the Gr(2,4) splatting library (`compute_derived`,
`condition_on_time`, `dv_to_pq`), which lives in a separate repository:

    https://github.com/Zentrum-fur-nachhaltige-Algorithmik/gr24-pipeline

Throughout this repository, and in the paper, that library is called
**`grassmann-gr24`**; the two names refer to the same code. It is not
pip-installable. Clone it under the name `grassmann-gr24` next to this
repository,

```bash
git clone https://github.com/Zentrum-fur-nachhaltige-Algorithmik/gr24-pipeline grassmann-gr24
```

or set `GRASSMANN_GR24=/path/to/checkout`. `gr24_needle/_lib.py` locates it.

## Layout

```
gr24_needle/     geometry.py  slice.py  ultrasound.py  simulate.py  tracker.py  chainfit.py
experiments/     exp1..exp11, exp16_velocity_kwave.py, fanout.py, modal_fanout.py,
                 wavesim.py, modal_wavesim.py, analyse_kwave.py,
                 diag_steep_kwave.py, focus_compare_kwave.py,
                 make_figures.py, report_tables.py, common.py
tests/           test_gr24_needle.py     (22 tests)
results/         *.json, *.png, tables.md, exp15_kwave/ (k-Wave frames)
```

`MATHEMATICS.md` is the companion to this file: which parts of the library are
called and from where, and how each finding depends on the Gr(2,4) model class.

## Running it

```bash
python3.12 -m venv .venv && .venv/bin/pip install torch 'numpy<2' matplotlib pytest
PYTHONPATH=. .venv/bin/python -m pytest tests -q          # 22 tests
cd experiments && export PYTHONPATH=..
```

**The evaluation.** The k-Wave frames are stored in `results/exp15_kwave/`,
so the tip errors of the paper are reproduced on a CPU without running the
simulation (a track is about two minutes of one core):

```bash
../.venv/bin/python exp16_velocity_kwave.py --vis-min 0.3 # the tracker of the paper (F19)
../.venv/bin/python exp16_velocity_kwave.py --frozen --methods detector,geometry,gated
                                                          # the detector, and the velocity fixed
../.venv/bin/python exp16_velocity_kwave.py               # the velocity estimated without the gate
../.venv/bin/python analyse_kwave.py                      # visibility and specular laws, fig5, fig6 (F18)
../.venv/bin/python diag_steep_kwave.py                   # the steep failure, per frame; fig7
```

**The k-Wave frames themselves** are rendered on [Modal](https://modal.com)
GPUs. The pipeline caches every transmit on a Modal Volume, so a later run
with more seeds renders only the new ones.

```bash
modal run modal_wavesim.py --probe                        # exp14, k-Wave toolchain check
modal run modal_wavesim.py --calib                        # exp15 calibration: PSF, slab
modal run --detach modal_wavesim.py --seeds 3 --frames 50 \
    --sequence in_plane,oblique,exit_cv,dropout,steep,bevel   # exp15: ~9 GPU-hours per seed
modal run modal_wavesim.py --status                       # ... then --fetch
```

**The model and the tracker's design** (exp1–exp11, each a few minutes or
less except exp3):

```bash
../.venv/bin/python exp1_geometry.py          # the algebra, against the library and Monte Carlo
../.venv/bin/python exp2_visibility.py        # visibility, plane-crossing prediction
../.venv/bin/python exp3_tracking.py --ablate # tracking on forward-model frames (slow: ~40 min)
../.venv/bin/python exp4_chain_horizon.py     # the extrapolation horizon
../.venv/bin/python exp5_runtime.py           # runtime
../.venv/bin/python exp6_observability.py     # what one frame determines
../.venv/bin/python exp7_outofplane.py        # the reflection symmetry
../.venv/bin/python exp8_slice_identities.py  # identities of the time-sliced covariance
../.venv/bin/python exp9_tip_lever.py         # conditioning of the tip extrapolation
../.venv/bin/python exp10_amp_ablation.py     # amplitude calibration
../.venv/bin/python exp11_error_modes.py      # tip error decomposed in the shaft frame
../.venv/bin/python make_figures.py
../.venv/bin/python report_tables.py          # regenerates results/tables.md
```

**The checks on forward-model frames** (exp12, exp13) are one driver run two
ways: `fanout.py` on local cores, `modal_fanout.py` on Modal with the same job
list and the same output schema. A `geometry` track is about 110 s of one
core alone, so exp12 took about three hours on an eight-core laptop, and the
angle and gauge grid is about 7 CPU-hours.

```bash
../.venv/bin/python fanout.py --seeds 10 --methods detector,geometry,direct,fused   # exp12
../.venv/bin/python fanout.py --seeds 10 --methods gated --out ../results/exp12_gated.json
../.venv/bin/python fanout.py --sweep --seeds 2 \
    --methods detector,geometry,gated                     # exp13, angle and gauge grid
modal run modal_fanout.py --sweep --seeds 2 --methods detector,geometry,gated
```

`--sweep` takes `--incls`, `--azims`, `--radii`, `--sigma-elevs` and
`--depths`; the last two default to the probe's own values, so the published
grid varies the first three.

Everything runs on CPU in float64 (F6 explains why float32 is not safe here).
The virtual environment is local to this directory and is not tracked.
Reproducing exp13 exactly needs the same CPU as well as the same seed: two runs
of the grid agree to rounding on the detector arm and differ by more than
0.5 mm on seven of 200 tracker runs (F17b);
`git log -p results/exp13_clinical_sweep.json` has both.

Figures: `results/fig5_kwave_frames.png` (k-Wave against the model's own
render, per regime), `fig6_kwave_visibility.png` (F18), `fig7_steep_diag.png`
(the `steep` failure, six diagnostic arms), `fig4_chain_horizon.png`
(extrapolation horizon); on forward-model frames, `fig1_regimes.png` (the six
regimes), `fig2_tracking_error.png` (per-frame error against the baseline) and
`fig3_visibility.png` (predicted against true in-plane mass).

## How this file relates to the paper

The paper does not use the finding numbers (F1–F19) or the experiment names
(exp1–exp16) of this repository in its text; its section "Code and data
availability" lists the script and result file behind each item. The same list,
from the side of the repository:

| item in the paper | script in `experiments/` | result file in `results/` |
| --- | --- | --- |
| Numerical check on the information matrix (§4.3) | `exp6_observability.py` | `exp6_observability.json` |
| Numerical check on the gain and the distance from the plane (§4.4) | `exp7_outofplane.py` | `exp7_outofplane.json` |
| §5, loss of precision in float32 | `exp1_geometry.py` | `exp1_geometry.json` |
| §5.3, runtime | `exp5_runtime.py` | `exp5_runtime.json` |
| §5.3, covariance calibration | `exp6_observability.py` | `exp6_observability.json` |
| k-Wave frames | `modal_wavesim.py` | `exp15_kwave/*.npz` |
| Figures 2 and 3; measurements of §6 | `analyse_kwave.py` | `exp15_kwave_summary.json`, `fig5_kwave_frames.png`, `fig6_kwave_visibility.png` |
| Tables 2 and 3; §6.5 | `exp16_velocity_kwave.py` | `exp16_velocity_kwave_*.json` |
| Table 4, Figure 4 | `diag_steep_kwave.py` | `exp15_steep_diag.json`, `fig7_steep_diag.png` |
| §6, source of the depth gradient | `focus_compare_kwave.py` | `exp15_focus_compare.json` |

The findings below are grouped in the order of the paper.

| paper | findings |
| --- | --- |
| §2 The model class | F1, F6, F13 |
| §3 The imaging plane as a second Schur complement | F2, F3, F5 |
| §4 Assumptions implicit in the model | F7, F8, F9, F11, F14 |
| §5 The tracker | F10 (design of the fusion), F12, F19 (velocity estimation) |
| §6 Evaluation on full-wave simulated B-mode | F18, F19 |
| not in the paper: checks on the tracker's own forward model | F3b, F10b, F16, F17, F17b |
| not in the paper: the extrapolation horizon | F4, F15 |

Two kinds of synthetic frames appear. *Forward-model frames* are produced by
the tracker's own renderer with tissue clutter and speckle added
(`gr24_needle/simulate.py`). Runs on them verify the implementation and the
optimiser and measure the spread over clutter seeds; in four of the six regimes
the tracker then fits the model that generated the data, so those tip errors
are consistency checks and not evidence of accuracy. *k-Wave frames* come from
an acoustic simulation independent of the forward model
(`experiments/wavesim.py`); the evaluation of the tracker is on these (F18,
F19).

The tracker of the paper estimates the velocity from the sequence of tips:
`TrackerConfig(estimate_velocity=True, vel_window=8, vel_vis_min=0.3)`. The
option is off by default in the code, so that the results obtained before it
existed (exp3–exp15) are reproduced unchanged. The tip errors quoted in the
paper's evaluation are those of exp16 (F19), computed on one machine; F18
records the first run of the same frames, on cloud CPUs, with the velocity
fixed.

---

# What was built

| module | what it is |
| --- | --- |
| `geometry.py` | `NeedleState`: a needle as one Gr(2,4) primitive, in the `(sigma_L, sigma_t, a)` chart that exposes the axial insertion speed |
| `slice.py` | the second Schur complement: conditioning the time-sliced primitive on the imaging plane; visibility, slab mass, plane-crossing prediction |
| `ultrasound.py` | the B-mode forward model: specular angular response, static tissue clutter, Rayleigh speckle and its negative log-likelihood |
| `simulate.py` | six ground-truth insertion regimes, including a constant-curvature bevel arc; `overrides=` varies one regime parameter at a time, which the angle and gauge grid uses |
| `tracker.py` | warm-started per-frame MAP, RANSAC bootstrap, detector-endpoint fusion and its gate, Laplace covariance |
| `chainfit.py` | K-segment total-least-squares fit of affine 2-planes to spacetime centreline points; extrapolation horizon |

Time conditioning, the `(p,q)` ↔ `(d_hat, v_perp)` chart map and `Sigma_3D(t0)`
are used from `grassmann-gr24` unchanged.

# Findings

Numbers are from `results/*.json`.

## The model class

**F1. A needle inserted along its own axis is exactly one Gr(2,4) primitive.**
(exp1.1) A Gr(2,4) primitive is a line moving at constant velocity, and a line
is invariant under sliding along itself. The axial insertion velocity, which is
nearly all of a needle's motion, is therefore not in the `(p, q)` direction
part of the parameterisation. It is in the off-diagonal entry `s_ab` of the
plane covariance `Sigma_k`. The conditioning algebra gives

```
Sigma_3D(t0) = sigma_L^2 d d^T,     sigma_L^2 = s_aa - s_ab^2/s_bb
drift        = a d_hat + v_perp,    a = s_ab/(s_bb lam),  v_perp = -(pxq)/(1+p.q)
```

and the map `(sigma_L, sigma_t, a) -> Sigma_k` is a bijection onto the
symmetric positive definite matrices, so the chart loses nothing in
expressiveness. Checked against the library over 400 random configurations:
axial and transverse drift reproduced to 6e-14, ratio of the second to the
first eigenvalue of `Sigma_3D(t0)` 1.1e-16 at the median. The tracker state has
11 coordinates: `(d_hat, v_perp, a, tip, log_amp)`.

**F6. Recovering `sigma_L` from the plane covariance is a cancellation, and
float32 loses it.** (exp1.2) `sigma_L^2 = s_aa - s_ab^2/s_bb` is a difference
of two nearly equal numbers, the larger of which exceeds the result by the
factor `1 + (a*sigma_t/sigma_L)^2`. With `a` = 10 mm/s and `sigma_L` = 0.5 mm:

| `sigma_t` | ratio | float64 err | float32 err |
| --- | --- | --- | --- |
| 0.5 s | 1.0e2 | 4e-15 | 4e-6 |
| 5 s | 1.0e4 | 1e-12 | 4e-4 |
| 100 s | 4.0e6 | 2e-10 | 7e-2 |
| 1000 s | 4.0e8 | 4e-8 | **3.0 (total loss)** |

The library's default dtype (`grassmann.trainable.DTYPE_DEFAULT`) is float32.
The tracker therefore works in float64, keeps `sigma_t` of the order of
seconds, and re-anchors the primitive at every frame instead of anchoring once
with a wide presence window (`geometry.py`, `tracker.propagate`).

**F13. Two identities of the time-sliced covariance hold only under
conditions.** (exp8) For a primitive with a temporal variance `sigma_tmp^2`
added, several identities of the conditioned covariance were checked against
the library. The rank of the conditioned covariance (1 without the temporal
variance, 2 with it) and the transverse- and axial-drift identities hold
unconditionally. Two further identities hold only conditionally:

* *the second eigendirection of the conditioned covariance is `v_hat`* holds
  when `s_ab = 0`. With a general `Sigma_k` the off-diagonal entry mixes `d_hat`
  in (minimum `|cos|` 0.009 over the sample).
* *the second eigenvalue equals `sigma_tmp^2 |v|^2`* is the narrow-shutter
  limit. Without approximation,
  `lambda_2 = sigma_tmp^2 |v|^2 * [lam^2 s_bb / (lam^2 s_bb + sigma_tmp^2)]`,
  so it holds to the extent that `sigma_tmp^2 << lam^2 s_bb`. Under general
  sampling the median ratio is 0.88 with a first percentile of 0.10; in the
  narrow-shutter regime it is 0.9999.

Both are properties of the algebra and not errors of the library. The second
matters here because a needle tracker uses a wide temporal window (F6), the
regime in which the approximation is worst.

## The imaging plane as a second Schur complement

**F5. The plane conditioning is singular on the raw primitive, and the lift is
a prerequisite.** (exp1.4) `Sigma_3D(t0)` has rank 1, so the conditioning
denominator is `n^T Sigma n = sigma_L^2 (n.d_hat)^2`, which is zero whenever
the shaft lies in the imaging plane. That is the most common pose and the one
in which the needle is most visible. On the raw primitive the visibility is a
delta function: 1 exactly in the plane and 0 at 0.5 mm from it.

The conditioning becomes well posed after a lift by two variances, both of
which are measured and not learned:

* the shaft radius `r` (0.35 mm for 22G, 0.64 mm for 18G), a property of the
  object, which enters as `Sigma <- Sigma + r^2 (I - d d^T)`;
* the elevational beam width `sigma_elev` (about 0.6 mm), a property of the
  sensor, which enters the conditioning denominator only.

The two act differently: the object lift changes the in-plane footprint and the
sensor width does not.

**F2. The second Schur complement is exact.** (exp1.3) Conditioning the lifted
primitive on the imaging plane, against 4 million Monte Carlo samples: the
conditional mean is reproduced to 0.02 mm, the covariance to 2%, and the
conditional density, which is the visibility scalar, to 1%.

**F3. In the forward model the visibility scalar is the brightness.** (exp2.1)
Sweeping the needle from −4 mm to +4 mm out of plane, the predicted in-plane
mass against the rendered peak intensity has Pearson r = 1.000000; the relation
is linear with maximum residual 1.1e-16 and slope `amplitude x specular(18
deg)`. This is an identity of the forward model. F18 measures the same law on
frames the model did not generate.

## Assumptions implicit in the model

The state space and the rendering map carry assumptions: a straight shaft at
constant velocity, an imaging plane fixed in transducer coordinates, and an
image that depends on the elevational coordinate only as the lift and the
visibility prescribe. The findings of this section follow from those
assumptions. They are properties of the model, and so of every estimate the
tracker produces, and each changes if the corresponding assumption changes.

**F7. With constant velocity and a fixed plane, the modelled needle crosses the
plane at most once.** (exp2.3) The out-of-plane offset of every shaft point of
a Gr(2,4) primitive is affine in `t`, and an affine function has at most one
zero. Over 2000 random states and 5 s each, 0 of 2000 cross the plane twice.
Consequently:

* the single crossing towards which the needle is moving, an exit or an entry,
  is predicted within the model, and is not available from a 2-D detector;
* a return after an excursion is outside the model class. It requires the
  elevational velocity to change sign, which in practice is the sonographer
  re-aiming. On such a sequence the tracker reports no return on the present
  trajectory and re-acquires the shaft when it reappears.

**F8. The rendering map does not distinguish the two sides of the imaging
plane.** (exp7.1, exp7.2) The rendered frame is unchanged when the needle state
is mirrored in the imaging plane: over 16 (azimuth, offset) configurations,
`max |I(pose) - I(reflected pose)| = 0` to machine precision. Reflection
commutes with constant-velocity motion, so the mirrored trajectory fits every
frame equally well. Two consequences:

1. The elevational part of the pose is estimated modulo reflection. The sign of
   the out-of-plane offset requires information from outside the frame: a
   needle guide, a steered or biplane acquisition, or an elevational beam
   profile that is not symmetric.
2. The configuration a 2-D detector supplies (shaft in the plane, `z = 0`,
   `d_z = 0`) is its own mirror image and is therefore a critical point of the
   likelihood: both elevational gradients vanish there, and a gradient method
   started there stays there. `initialise_from_frame` starts off the plane for
   this reason; the sign of the starting offset is arbitrary.

**F9. With the symmetry broken, `|z|` is identifiable only if the brightness is
pinned.** (exp7.3) `|z|` enters the frame only through the visibility scalar,
which multiplies the echo amplitude. With a free amplitude and a shaft parallel
to the plane the two are degenerate. A calibrated amplitude restores
identifiability, and so does an oblique shaft, whose parts lie at different
`|z|` and give a brightness gradient along the shaft that a global gain cannot
reproduce. Mean `|z|` error with a free amplitude: 0.47 mm for a shaft parallel
to the plane, 0.00 mm at 4.5 deg azimuth; 0.00 mm throughout with a calibrated
amplitude. The gradient cue is also a vulnerability: any other source of a
brightness gradient along the shaft is read as elevation (F18).

**F11. A frame rendered at its anchor time determines six of the eleven state
coordinates.** (exp6.1) The observed information matrix has five null
eigenvalues (four at 1e-14 of the largest, one within 3e-5 of it; the count is
4–6 across the four frames tested): the four velocity coordinates `(v_perp, a)`
and the norm gauge of `d_hat`. The velocity directions are structural. At the
anchor time the drift is `dt * (a d_hat + v_perp)` with `dt = 0`, so the
velocity does not enter the frame; it is acquired across frames, through the
displacement between them. Among the six observable directions the softest is
a mixture of the out-of-plane offset, the shaft direction and the amplitude,
the degeneracy of F9, and the stiffest is the in-plane shaft direction, which a
2-D detector also measures.

**F14. Placing the tip beyond the plane crossing divides the elevational
estimate by `sin(azimuth)`.** (exp9) A shaft at azimuth `eps` crosses the plane
at one point, and the tip lies at arc distance
`s = (z_tip - z_cross)/sin(eps)` beyond it:

| azimuth | lever `1/sin(eps)` | tip error from 0.1 mm in z | from 0.5 deg in eps |
| --- | --- | --- | --- |
| 1 deg | 57x | 5.7 mm | 10.0 mm |
| 4.5 deg | 12.7x | 1.3 mm | 2.2 mm |
| 10 deg | 5.8x | 0.6 mm | 1.0 mm |
| 20 deg | 2.9x | 0.3 mm | 0.5 mm |

The evidence for `eps` is also a short baseline: at 4.5 deg the shaft is
visible over 24 mm and spans 1.9 mm of elevation. On forward-model frames of
the `oblique` regime the tracker is accordingly worse than the detector on the
frames where the tip is out of plane (9.54 mm against 5.31 mm median, one
seed). The detector does not extrapolate; it reports the end of the visible
streak, and its error is bounded. The lever is known exactly from the state, so
the tracker can report it per frame. F17 shows that the lever is not a reason
to prefer a large azimuth.

## The tracker

**F10. The tip error of the geometry is almost entirely axial, and a 2-D
detector measures that direction directly.** (exp11, exp6.1) Tip error
decomposed in the shaft frame, over three clutter seeds and two regimes of
forward-model frames:

| component | median error |
| --- | --- |
| transverse (in-plane, perpendicular to the shaft) | **0.02 - 0.14 mm** |
| elevational (out of plane) | **0.03 - 0.09 mm** |
| axial (along the shaft) | 0.27 - 0.76 mm, with excursions to 5.3 mm |

The worst frame is 99–100% axial in all six runs. The data term determines the
shaft line and its distance from the imaging plane to well under 0.2 mm, and it
observes the position of the tip along that line only weakly: a needle sliding
within its own silhouette changes the image only at the ends of the shaft. A
detector does not infer the tip; it reports the end of the bright run.

The two are therefore complementary, and the tracker fuses them
(`TrackerConfig.use_endpoint`): the detector's endpoint enters as an
observation of the axial coordinate alone, projected on the predicted in-plane
shaft direction so that it cannot perturb the two directions the geometry
already determines. The observation can be gated by the model's own predicted
tip visibility (`gate_endpoint`), so that it is ignored when the model places
the tip outside the slab, where the endpoint is the end of the visible streak
and not the tip. In the tables, `geometry` is the tracker without the endpoint
term, `fused` with it, and `gated` with the gated term. The fusion requires a
detector, at about 70–150 ms per frame for the RANSAC front end, so the method
is a geometric layer on top of a 2-D detector and not an alternative to one.
F10b measures the fusion.

**F12. The Laplace covariance is over-confident by about 15x, for a
quantitative reason.** (exp6.2) Against the empirical error spread over
independent speckle and clutter seeds on forward-model frames, the reported
standard deviations are 12–20x too small. The data term treats all 43,200
pixels as independent, while speckle is correlated over the point-spread
function, at about 11 pixels per resolution cell, and the likelihood
over-counts the evidence by about that factor. Calibrated covariances need a
correlated noise model or an empirical inflation. Until then the
eigenstructure is usable and the diagonal is not.

## Evaluation on full-wave simulated B-mode

**F18. On frames from an independent full-wave simulation, the visibility law
and the specular law of the model are reproduced, the tracker has a lower tip
error than a 2-D detector where the tip leaves the slab, and it fails in one
regime.** (exp15) `experiments/wavesim.py` builds B-mode frames from physics
that the tracker's forward model does not contain: a 3-D k-Wave simulation
(18.1 million cells at 0.1 mm) of a steel cylinder in attenuating, scattering
tissue with fascia sheets, imaged by a 128-element 4 MHz linear array with a
lens focused at 18 mm elevationally, one plane-wave transmit per frame,
delay-and-sum beamforming at f/0.5, a time-gain curve fitted once on a
background frame, and 20 dB electronic noise. Everything the forward model
assumes (the Gaussian slab, the specular law, the Gaussian point-spread
function, per-frame speckle) is here emergent. The six regimes were rendered at
50 frames each for three seeds, each seed with its own realisation of the
tissue and of the noise (302 transmits per seed at about 110 s each on a GPU,
about nine GPU-hours per seed). The gain is set once per seed so that frame 0
of `in_plane` has the model's shaft brightness, and the unchanged tracker is
run on the k-Wave frames and, for reference, on forward-model frames of the
same kinematics.

*Tracking.* Median 3-D tip error in mm on the k-Wave frames: the median over
the three seeds of the per-run median, with the range over seeds in
parentheses (the full table is under Results):

| regime | `detector` | `geometry` | `gated` |
| --- | --- | --- | --- |
| `in_plane` | 0.50 (0.46–0.51) | 0.67 (0.54–0.68) | 0.64 (0.53–0.70) |
| `oblique` | 0.97 (0.95–0.97) | 0.67 (0.66–0.70) | 0.66 (0.62–0.70) |
| `exit_cv` | 1.07 (1.06–1.08) | 0.68 (0.66–0.70) | 0.66 (0.63–0.69) |
| `dropout` | 5.53 (4.51–5.68) | 3.16 (2.75–3.22) | 3.21 (2.60–3.39) |
| `steep` | 0.88 (0.85–0.95) | 11.90 (8.84–12.57) | 5.95 (5.59–8.28) |
| `bevel` | 0.86 (0.69–0.86) | 0.66 (0.61–0.73) | 0.70 (0.65–0.71) |

* The results vary little across the seeds.
* In the three regimes in which the tip leaves the slab (`oblique`, `exit_cv`,
  `dropout`) the geometry has a lower error than the detector in every seed, on
  frames it did not generate; on `bevel` in two of the three seeds.
* On `in_plane` the detector is lower in every seed, by 0.08–0.17 mm.
* Restricted to the frames where the tip is outside the slab, the geometry has
  the lower error in `dropout` (2.8–3.8 mm against 11.8–12.1 mm) and `oblique`
  (5.6–7.2 against 8.2–8.4), and the higher error in `exit_cv` (4.5–5.9 against
  2.3–4.3).
* `steep` fails in every seed (8.8–12.6 mm for the geometry). It is not a tail
  effect: the geometry is off the needle for the whole sequence. The mechanism
  and a fix are below.
* On the forward-model frames of the same kinematics the spread over seeds is
  larger, and in one of the three seeds the geometry has errors of 3.2–4.6 mm
  in five regimes, in line with the worst-seed errors of F10b.

*What the physics agrees with.*

* **The visibility law.** In the four regimes where the needle leaves the
  plane, the k-Wave shaft brightness (a windowed maximum along the true
  centreline, with no renderer in between) follows the model's visibility
  scalar at r = 0.98–0.99 (`exit_cv`), 0.98–0.99 (`dropout`), 0.77–0.90
  (`bevel`) and 0.69–0.85 (`oblique`) over the three seeds; fig6 shows seed 1.
  `in_plane` and `steep` keep the needle in the plane, so their visibility
  scalar is constant and no correlation is defined.
* **The specular law.** The model says a 52 deg shaft returns 0.35 of what a
  20 deg shaft returns. k-Wave puts the ratio between 0.23 and 0.47 over the
  `steep` sequence, 0.37 at the median (seed 1), so `kappa = 0.5` is within the
  measured range.
* **The point-spread function.** Point targets at 12 mm depth come back
  0.34 mm lateral and 0.17–0.25 mm axial (1 sigma) against the model's
  0.35 x 0.20.

*What it disagrees with* (seed 1).

* **The slab is wider than 0.6 mm and is not Gaussian.** A point target's
  brightness against its elevational offset, at 12 mm: 1.00 at 0, 0.93 at
  0.5 mm, 0.59 at 1.0, 0.17 at 1.5, 0.07 at 2.0; flat-topped, then steep. A
  Gaussian fit gives sigma 0.85 mm. The k-Wave shaft accordingly fades later
  than the model and bottoms out at 0.15–0.20 of its in-plane value where the
  model goes to zero.
* **Brightness depends on depth, and the model's does not.** With the needle in
  the plane throughout, the k-Wave shaft brightens by at least 1.3x over the
  `in_plane` sequence and 2.7x over `steep`, and within a frame along the shaft
  by +64% per 10 mm of depth on `in_plane` and +88% on `steep`. The model's
  amplitude and slab width are constants. Two measurements locate the source
  (`focus_compare_kwave.py`). First, with the time-gain compensation divided
  out, the `steep` shaft does not brighten with depth; the gradient is one of
  the shaft relative to the speckle, because the specular echo of the shaft
  decays with depth more slowly than the diffuse echo to which the gain is
  fitted. Second, re-rendering `steep` with the lens focus moved from 18 mm to
  9 mm lowers the within-frame gradient from +79% to +61% per 10 mm, and the
  tracker fails as before. The position of the focus accounts for about a
  quarter of the gradient. Why the specular echo decays more slowly than the
  speckle has not been isolated.

*The steep failure* (seed 1). Along the k-Wave `steep` shaft, brightness rises
with depth, from 0.12 at 0–4 mm to 0.64 at 20–24 mm, against a constant along
the forward-model shaft. A brightness gradient along the shaft is the cue that
F9 reads as elevation. `experiments/diag_steep_kwave.py` separates the cause
from the route by which it acts. Median tip error in mm, with the error of the
state each track starts from:

| arm | frames | `geometry` | `gated` | start |
| --- | --- | --- | --- | --- |
| A | k-Wave, as above | 12.68 | 5.15 | 15.4 |
| B | k-Wave, depth gradient divided out | 0.69 | 0.71 | 0.9 |
| C | synthetic, the same gradient multiplied in | 29.94 | 10.42 | 29.7 |
| D | synthetic, as above | 0.54 | 0.52 | 0.8 |
| E | k-Wave, bootstrap deferred to frame 7 | 0.54 | 0.58 | 1.0 |
| F | k-Wave, started from the ground truth at frame 0 | 12.86 | 0.30 | 0.0 |

The gradient is the cause (B recovers, C fails), and it acts by two routes.

* *The bootstrap.* The shallow shaft at frame 0 is a tenth as bright as the
  deep shaft. The RANSAC detector on that frame lands 15 mm off (its own error
  is 15.4 mm at frame 0, 10.7 mm at frame 5 and about 1 mm from frame 10 on),
  and the warm-started MAP does not leave that basin. Under the tracker's own
  likelihood the ground truth scores worse than the estimate in frames 0–8 (the
  model expects a shaft of brightness 0.27 where k-Wave shows 0.03–0.1) and
  better in all 41 remaining frames, by about 5000 nats per frame in the second
  half. Arm E defers the bootstrap to the first frame from which three
  consecutive detections advance like a needle being inserted, each step within
  half to twice the nominal 0.5 mm per frame. That is frame 7. (A rule based on
  agreement alone accepts frame 0, since a stable false positive passes a
  stability test.) From there the geometry holds 0.54 mm median and 0.73 mm p90
  over the remaining 43 frames, the forward-model figure, on frames the model
  did not generate, by a rule the tracker can apply itself.
* *The direction.* Arm F starts from the exact ground-truth state at frame 0
  and still loses the needle, the error growing by 0.5 mm per frame, the
  insertion speed. In the seven frames where the shallow shaft is a tenth as
  bright as the specular law predicts, the amplitude is frozen by calibration
  and the elevation is pinned at zero by the critical point of F8, so the only
  free parameter that can dim the model is the inclination, through the
  specular law; the direction rotates from 52 to 82 deg in the fit of frame 0
  and stays there. Putting
  that one field into a hand-built state at the same lag reproduces the
  failure, and no other field does. Started from the ground truth at frame 7,
  the same arm holds to ±0.3 mm.

The model is therefore wrong on a shallow steep shaft, by a depth dependence of
the brightness that it lacks. The two fixes are the two arms: defer the
bootstrap until the shaft is visible (E), or give the brightness model a depth
term (B, done by hand).

Caveats: three seeds for the tracking results and the visibility correlations,
one seed for the other measurements and the diagnostic arms; one scanner
configuration; plane-wave transmit; a blunt cylinder for the tip.

**F19. The insertion speed is recovered from the sequence of tips; the
elevational velocity is not; and the update must be gated on visibility.**
(exp16) A frame rendered at its anchor time has zero data gradient in
`(a, v_perp)` (F11), so without further action they keep their bootstrap
values, `a = 8 mm/s` and `v_perp = 0`, against a true insertion speed of
10 mm/s. `TrackerConfig.estimate_velocity` sets, after each frame, `w` to the
least-squares slope of the last `vel_window = 8` per-frame tips against time,
and splits it along and across `d_hat`. `exp16_velocity_kwave.py` tracks the
stored k-Wave frames of exp15 again in three settings, all on one machine:
velocity fixed, velocity estimated with the gate `vel_vis_min = 0.3`, and
velocity estimated without a gate. No simulation is run.

Estimated axial speed, mm/s, median over frames 10–49 (`geometry`, gated
update):

| regime | seed 1 | seed 2 | seed 3 |
| --- | ---: | ---: | ---: |
| `in_plane` | 10.1 | 9.9 | 9.8 |
| `oblique` | 9.5 | 10.2 | 9.7 |
| `exit_cv` | 10.1 | 10.6 | 10.1 |
| `dropout` | 10.3 | 9.0 | 9.3 |
| `steep` | 8.2 | 7.8 | 8.1 |
| `bevel` | 10.1 | 10.4 | 10.1 |

In `steep` the track is lost (F18) and places the tip outside the slab, so the
gate does not open. The in-plane part of `v_perp` has a median error of
0.1–0.4 mm/s (0.7 in one `dropout` run). The elevational part is poorly
determined: error 0.1–2 mm/s (5 in one `dropout` run), against a true 1.5 mm/s
in `exit_cv`.

Median 3-D tip error in mm, median over three seeds (range):

| regime | detector | geometry, fixed | gated, fixed | geometry, estimated | gated, estimated | geometry, estimated without gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `in_plane` | 0.50 (0.46–0.51) | 0.64 (0.52–0.68) | 0.65 (0.54–0.67) | 0.62 (0.51–0.69) | 0.63 (0.53–0.70) | 0.62 (0.51–0.69) |
| `oblique` | 0.97 (0.95–0.97) | 0.68 (0.66–0.73) | 0.68 (0.67–0.71) | 0.66 (0.65–0.71) | 0.66 (0.64–0.71) | 0.68 (0.65–0.72) |
| `exit_cv` | 1.07 (1.06–1.08) | 0.69 (0.64–0.74) | 0.69 (0.63–0.70) | 0.67 (0.64–0.74) | 0.67 (0.63–0.71) | 0.67 (0.62–0.76) |
| `dropout` | 5.53 (4.51–5.68) | 3.01 (2.69–3.69) | 3.25 (2.85–3.30) | 2.62 (1.63–6.80) | 2.59 (2.57–6.17) | 13.75 (13.18–20.95) |
| `steep` | 0.88 (0.85–0.95) | 11.71 (8.81–12.68) | 5.62 (5.15–6.12) | 11.71 (8.81–12.68) | 5.62 (5.15–6.12) | 11.63 (9.00–12.46) |
| `bevel` | 0.86 (0.69–0.86) | 0.69 (0.61–0.71) | 0.69 (0.61–0.74) | 0.71 (0.64–0.71) | 0.70 (0.63–0.70) | 0.70 (0.64–0.70) |

* The estimate changes the median tip error by at most 0.02 mm in the four
  regimes where the tracker holds the needle. In `dropout` the median falls
  and the spread over seeds widens: an error in the velocity held through the
  1.55 s in which the needle is unseen is not corrected.
* Without the gate the estimate fails in `dropout`. When the tip leaves the
  slab the per-frame tips stop advancing, the fitted speed falls to zero and
  below, and the prediction does not reach the place where the needle
  reappears. The gate was introduced after this observation on the same three
  seeds; the threshold 0.3 and the window 8 were set once and not tuned.
* The fixed-velocity column repeats the tracks of F18 on a different machine.
  The per-run medians differ from those of F18 by at most 0.05 mm in
  `in_plane`, `oblique`, `exit_cv` and `bevel`, by up to 0.5 mm in `dropout`,
  and by 3.1 mm in one gated `steep` run (compare F17b).

Components of the tip error, mm, median over seeds of the per-run median
(`geometry` with the velocity estimated, against the detector; scored modulo
the reflection, see Baseline):

| regime | axial, detector | axial, geometry | transverse, detector | transverse, geometry | elevational, detector | elevational, geometry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `in_plane` | 0.46 | 0.41 | 0.19 | 0.12 | 0.00 | 0.41 |
| `oblique` | 0.91 | 0.47 | 0.27 | 0.20 | 0.61 | 0.37 |
| `exit_cv` | 0.46 | 0.49 | 0.29 | 0.30 | 0.94 | 0.36 |
| `dropout` | 3.04 | 1.12 | 0.33 | 0.76 | 1.67 | 2.38 |
| `bevel` | 0.72 | 0.18 | 0.28 | 0.30 | 0.26 | 0.53 |

* The detector reports `z = 0`, so its elevational error is the distance of
  the true tip from the plane. Where the needle stays in the plane that is
  zero and the tracker's estimate of the offset is a pure cost (`in_plane`,
  0.41 mm); where the needle leaves the plane the tracker's estimate is the
  gain (`oblique`, `exit_cv`).
* In `bevel` the gain is axial (0.18 against 0.72 mm) and the elevational
  error is larger than the detector's. In `dropout` the elevational error
  varies from 0.9 to 6.5 mm over the seeds, which is the spread of the tip
  error noted above.
* `steep` is omitted: the track is lost.

Files: `results/exp16_velocity_kwave_frozen.json`,
`results/exp16_velocity_kwave_w8_v0.3.json` (gated),
`results/exp16_velocity_kwave_w8_v0.json` (no gate).

## The extrapolation horizon

The usefulness of the model for bridging a dropout depends on how long a
constant-velocity extrapolation of the tip stays accurate, compared with
typical dropout durations. The criterion used here is that the tip horizon
exceed the dropout duration.

**F4. A K-segment chain is an adequate model of a bevel-curved needle, and K is
small.** (exp4.1) RMS residual from the best-fitting affine 2-plane over a 1 s
window, at the worst published curvature (R = 120 mm): 0.41 mm at K = 1 and
0.094 mm at K = 3.

**F15. The horizon is set by estimation noise, not by curvature, and the shaft
horizon and the tip horizon are different numbers.** (exp4.2, exp4.3)
`chainfit.extrapolation_horizon` returns two horizons:

* the *shaft* horizon, from the perpendicular distance to the predicted line,
  which is blind to sliding along the shaft;
* the *tip* horizon, from the full 3-D distance between the predicted and the
  true tip. This is the clinical number and the stricter one.

With perfect annotations the horizon is set by bevel curvature alone: several
seconds at R = 320 mm and above, 1.0–1.9 s at R = 120 mm. With annotation
noise, the noise determines it: at 1 mm of noise the 1 mm horizon collapses to
zero. With R = 320 mm, 0.25 mm annotation noise (about 1.5 B-mode pixels), a
1 s fit window and the 1.55 s dropout of the `dropout` regime:

| | 1 mm tolerance | 2 mm tolerance |
| --- | --- | --- |
| shaft horizon | 1.85 s | 3.05 s |
| **tip** horizon | **0.85 s** | **2.55 s** |
| measured dropout | 1.55 s | 1.55 s |

These are one annotation-noise draw (seed 0, exp4.4). The 8-seed median for
the same setting (exp4.3) is 1.40 s / 2.85 s for the tip and 1.85 / 3.00 s for
the shaft. The criterion is met at 2 mm and marginal at 1 mm. Quoting the shaft
horizon as the tip horizon would overstate the capability about threefold: at
0.25 mm noise and a 0.5 s window the shaft horizon is 2.0 s and the tip horizon
0.6 s.

The achieved horizon of the tracker is shorter. On forward-model frames exp3
measures 6.6 mm median tip error through the `exit_cv` blackout, because the
tracker's effective velocity noise exceeds the 0.25 mm annotation noise assumed
here.

`chainfit.py` takes `(T, P, 3)` centrelines and `(T,)` times, and runs
unchanged on an annotated real sequence.

## Checks on the tracker's own forward model

The findings of this section are not in the paper. They are measured on
forward-model frames (see "How this file relates to the paper"), where in four
of the six regimes the tracker fits the model that generated the data. They
verify the implementation and the optimiser and give the spread over clutter
seeds; their tip errors are not evidence of accuracy.

**F3b. The predicted visibility survives the round trip through the tracker,
except at steep insertion.** (exp3, fig3) Mean absolute error between predicted
and true in-plane mass, over 50 frames, with the pose estimated by the tracker
from speckled frames:

| regime | mean abs. error | mean predicted | mean true |
| --- | --- | --- | --- |
| `in_plane` | 0.035 | 0.879 | 0.914 |
| `oblique` | 0.051 | 0.349 | 0.394 |
| `exit_cv` | 0.030 | 0.314 | 0.312 |
| `dropout` | 0.022 | 0.221 | 0.230 |
| `bevel` | 0.058 | 0.507 | 0.522 |
| **`steep`** | **0.186** | **0.728** | 0.914 |

Five of six are within 0.06, including the rise and fall through a total
dropout. `steep` is a 20% underestimate. The specular angular response and the
out-of-plane visibility both act on brightness alone; at 52 degrees the angular
response is 0.29, so most of the dimness is angular, and an error in the
estimated inclination passes directly into the visibility. The visibility
scalar should be treated as unreliable at steep insertion.

**F10b. The fusion with the detector endpoint reduces the worst-seed error.**
(exp12) Over 10 clutter seeds the fusion lowers the median axial error in five
of the six regimes (0.88 -> 0.71 mm on `oblique`, 0.76 -> 0.69 on `exit_cv`;
the exception is `dropout`, 1.59 -> 2.45).

* **The dominant effect is on the worst seed, not on the median.** With the
  gated version, the worst-seed tip error falls from 17.70 mm to 0.46 on
  `steep`, from 3.47 to 0.40 on `bevel` and from 3.02 to 1.91 on `oblique`; the
  ungated fusion gives 7.92, 0.40 and 1.33. This is not visible at one seed.
* **The ungated fusion is harmful where the tip is out of plane**, because
  there the detector's endpoint is the end of the visible streak and the tip is
  beyond the plane crossing. The out-of-plane error rises on `exit_cv` (3.15 ->
  7.23) and `dropout` (3.10 -> 6.52). The gate removes part of this: the
  out-of-plane error on `oblique` falls to 2.33 mm, below the unfused 5.80, and
  on `dropout` to 5.00, still above the unfused 3.10. A better observation
  model would predict where the visible end should be, using the crossing of
  F7; it is not built.

**F16. The two evaluations of the time slice give the same estimates.** (exp12)
`NeedleState.condition_on_time_direct` writes the conditioned mean and
covariance from the explicit time-slice formula of F1
(`Sigma_3D(t0) = sigma_L^2 d d^T`, drift `a d_hat + v_perp`) in place of the
library path `dv_to_pq -> compute_derived -> condition_on_time`, and leaves
everything downstream untouched. It agrees with the library path on the
covariance to better than 1e-10 over 300 random states at the anchor time, and
exactly on the mean and the amplitude
(`tests/test_gr24_needle.py::test_direct_slice_matches_the_library_at_the_anchor`).
Median tip error over 10 seeds with each evaluation in the tracker:

| regime | library chart | explicit formula | difference | seed IQR |
| --- | --- | --- | --- | --- |
| `in_plane` | 0.44 | 0.49 | 0.05 | 1.13 |
| `oblique` | 0.96 | 0.90 | 0.06 | 2.12 |
| `exit_cv` | 0.91 | 0.98 | 0.07 | 2.63 |
| `dropout` | 2.96 | 2.61 | 0.35 | 1.33 |
| `steep` | 0.48 | 0.47 | 0.02 | 0.29 |
| `bevel` | 0.40 | 0.37 | 0.02 | 0.86 |

Every difference is inside the seed-to-seed spread, by 4x on `dropout` and by
20x or more elsewhere. The explicit formula was also the more reproducible of
the two: exp12 was run on cloud CPUs and again on one local machine, and the
ten-seed medians of the explicit formula agree between the two runs to
0.01 mm in every regime, while those of the library chart differ by up to
0.20 mm (compare F17b). The numbers here are those of the local run. The two are evaluations of the same model, so the
comparison bears on the implementation only: the tracker can be implemented
from the formula of F1 without the library's chart machinery, and in that form
it is better conditioned, since it never forms `s_aa - s_ab^2/s_bb` (F6). The
agreement is expected. In ultrasound the operation on the primitive is
conditioning and not perspective projection, and the chart machinery of the
library serves the analytic screen-space Jacobian of the projection
(`MATHEMATICS.md`, §5). The state space, the rendering map and the findings of
the sections above are those of the Gr(2,4) primitive in either implementation.

**F17. Azimuth sets the operating envelope.** (exp13) A grid of 5 inclinations
x 5 azimuths x 2 gauges x 2 clutter seeds x 3 methods = 300 tracks, each the
`in_plane` regime with the pose overridden, so that only the swept parameter
changes between cells. Median 3-D tip error in mm, marginal over the other two
axes:

| | 0 deg | 2 deg | 5 deg | 10 deg | 20 deg |
| --- | --- | --- | --- | --- | --- |
| azimuth, `detector` | 0.19 | 0.49 | 1.28 | 4.78 | 8.89 |
| azimuth, `geometry` | 0.36 | 0.43 | 1.12 | 3.70 | 7.49 |
| azimuth, `gated` | 0.32 | 0.41 | 0.91 | 4.05 | 6.76 |

| | 10 deg | 20 deg | 30 deg | 40 deg | 52 deg |
| --- | --- | --- | --- | --- | --- |
| inclination, `detector` | 1.35 | 1.11 | 1.18 | 1.12 | 1.78 |
| inclination, `geometry` | 1.13 | 1.79 | 1.12 | 1.08 | 0.94 |
| inclination, `gated` | 1.20 | 1.11 | 1.20 | 0.71 | 1.05 |

Azimuth dominates for every method, and the usable envelope is about 5 degrees:
the error rises 21x (`geometry`) to 47x (`detector`) from 0 to 20 deg, while
the spread over 10–52 deg of inclination is 0.94–1.79 mm and not monotone. The
worst cell is steep and oblique (`incl 52 / azim 10 / 22G`, 19.8 mm).

This qualifies F14. The lever shrinks as the azimuth grows, but the fraction of
frames with the tip outside the slab grows faster:

| azimuth | frames of 50 with the tip out of plane | error on those frames |
| --- | --- | --- |
| 0–2 deg | 0.0 | — |
| 5 deg | 9.9 | 1.87 mm |
| 10 deg | 28.5 | 6.80 mm |
| 20 deg | 38.1 | 9.67 mm |

F14 describes the conditioning of one extrapolation and F17 the accuracy of a
sequence. The lever is the right quantity to report per frame; it is not a
reason to prefer a large azimuth.

Gauge matters asymmetrically: 18G against 22G (radius 0.64 against 0.35 mm) is
1.24x for the detector and 3.1x for the geometry (1.80 -> 0.59 mm). A thicker
shaft has a larger in-plane footprint, and the plane conditioning of F5 is
better posed. Head to head, the geometry has the lower error in 28 of the 50
grid cells, by at most 4.5x (`incl 30 / azim 20 / 18G`), and the higher by at
most 3.0x (`incl 40 / azim 0 / 18G`); the wins cluster where the tip is out of
plane and the losses at azimuth 0.

**F17b. The geometry arm is not bit-reproducible across machines, and the
differences are where F14 predicts ill-conditioning.** (exp13, run twice) The
grid was run twice on Modal from identical code and seeds. The `detector` arm
came back identical to rounding (under 1e-14 mm) in all 100 runs. The
`geometry` and `gated` arms came back identical in 82 and 84 of 100, and seven
runs moved by more than 0.5 mm, the largest from 6.20 to 3.08 mm; all seven are
at azimuth >= 2 deg and five at 10 or 20 deg. Modal schedules workers on
heterogeneous CPUs, the BLAS kernels differ, and float64 sums associate
differently at the 1e-16 level. RANSAC on a fixed seed is immune to this; a
warm-started descent on a surface whose conditioning is governed by
`1/sin(azimuth)` is not, and a rounding-level perturbation of an early frame
can end in a different basin. The marginals of F17 are stable to about 0.2 mm
on the azimuth axis and 0.5 mm on the inclination axis; an individual
high-azimuth cell is reproducible only to about 3 mm. A deployment must pin its
arithmetic (BLAS, thread count, machine class).

---

# Open problems

## Engineering

1. **Frame rate.** The cost is the render, once per optimiser iteration, not
   the state. The cheapest configuration that still tracks runs at about
   5–6 Hz on four CPU threads with an exact region-of-interest crop (Results,
   Runtime). The remaining cost is diffuse small-tensor work, which needs
   `torch.compile` or a restructured prologue more than a larger machine.
2. **A background model** is required. Without a tissue-echo estimate the
   speckle likelihood moves the needle onto the nearest bright interface (the
   likelihood and background ablations of exp3, in `results/tables.md`). A
   pre-insertion reference frame is enough.
3. **A tighter tile bound for high-aspect primitives**, if the renderer moves
   to the library's CUDA rasterizer: a needle at 100:1 aspect ratio in an
   axis-aligned box is mostly empty box.
4. **Amplitude calibration** (F9). At azimuth 0, where the degeneracy is live
   (exp10): median tip error 0.30 mm calibrated offline, against 0.55 mm from a
   bootstrap fit and 0.39–0.42 mm left free, with p90 rising from 0.39 mm to
   1.6 mm, and fitted amplitudes of 0.43–1.43 against a true 0.92. Calibrate
   offline, or bootstrap only on a frame where the shaft is in the plane.
5. **A depth term in the brightness model**, and a bootstrap that waits until
   the shaft is visible (F18).
6. **A joint velocity estimate.** The velocity is fitted to per-frame tips
   (F19). Fitting a window of frames with a common anchor would estimate it
   from the data term directly, and might recover the elevational part.

## Research

7. **Breaking the reflection symmetry (F8).** Without extra information the
   tracker reports `|z|` and not `z`. In increasing order of cost: a needle
   guide fixes the side mechanically; a biplane or 3-D probe removes the
   ambiguity; an asymmetric elevational aperture would break it in software but
   changes the transducer.
8. **Initialisation and re-acquisition** are 2-D detection problems. The method
   requires a detector and, after F18, a rule for when to trust it.
9. **Curvature beyond a short chain.** F4 shows K = 3 is enough for a rigid
   bevel arc. Steering by bevel flips produces S-curves that a chain of
   independent primitives fits only by adding segments.
10. **Calibrated covariances** (F12).

## Data

11. Everything here is synthetic. In order of value:
    * a sequence with annotated 2-D shaft and tip, to run `chainfit.py` and
      obtain the real `K` and the real horizon;
    * a sequence with 3-D ground truth (EM tracker, robot encoder or CT), to
      test the out-of-plane estimates;
    * frames in which the needle is absent, which are self-labelling and test
      the visibility prediction without 3-D ground truth.

---

# Results tables

`results/tables.md` holds the tables generated by `experiments/report_tables.py`
from `results/*.json`: tracking on forward-model frames (exp3), the ten-seed
comparison (exp12), the likelihood and background ablations (exp3), runtime
(exp5), single-frame observability and covariance calibration (exp6), the
error decomposition (exp11), amplitude calibration (exp10), the tip lever
(exp9), out-of-plane identifiability (exp7), the angle and gauge grid (exp13)
and the extrapolation horizons (exp4). The tables below are not generated by
that script.

### k-Wave frames, three seeds (exp15)

50 frames per regime, tracked on k-Wave frames and on forward-model
("synthetic") frames of the same kinematics. 3-D tip error in mm: the median
over three seeds of the per-run median, the range over seeds, and the median
over seeds of the per-run 90th percentile. Source:
`results/exp15_kwave_tracks.json`; the earlier one-seed run is kept as
`results/exp15_kwave_tracks_seed1.json`.

| regime | method | k-Wave median (range) | k-Wave p90 | synthetic median (range) | synthetic p90 |
| --- | --- | --- | --- | --- | --- |
| `in_plane` | `detector` | 0.50 (0.46–0.51) | 4.00 | 0.22 (0.14–1.36) | 5.27 |
| `in_plane` | `geometry` | 0.67 (0.54–0.68) | 1.04 | 0.37 (0.31–4.30) | 2.63 |
| `in_plane` | `gated` | 0.64 (0.53–0.70) | 1.13 | 0.40 (0.30–4.06) | 2.95 |
| `oblique` | `detector` | 0.97 (0.95–0.97) | 7.75 | 0.80 (0.70–1.16) | 8.10 |
| `oblique` | `geometry` | 0.67 (0.66–0.70) | 6.50 | 1.14 (0.59–3.50) | 4.77 |
| `oblique` | `gated` | 0.66 (0.62–0.70) | 6.45 | 1.37 (0.56–2.70) | 5.34 |
| `exit_cv` | `detector` | 1.07 (1.06–1.08) | 10.92 | 1.10 (1.00–1.45) | 16.09 |
| `exit_cv` | `geometry` | 0.68 (0.66–0.70) | 5.83 | 1.06 (0.46–4.50) | 3.02 |
| `exit_cv` | `gated` | 0.66 (0.63–0.69) | 5.85 | 0.80 (0.61–2.69) | 15.25 |
| `dropout` | `detector` | 5.53 (4.51–5.68) | 15.75 | 6.21 (4.96–7.79) | 14.03 |
| `dropout` | `geometry` | 3.16 (2.75–3.22) | 4.57 | 2.78 (2.35–3.08) | 4.36 |
| `dropout` | `gated` | 3.21 (2.60–3.39) | 9.31 | 3.37 (3.12–4.54) | 6.68 |
| `steep` | `detector` | 0.88 (0.85–0.95) | 6.75 | 0.61 (0.35–1.59) | 8.09 |
| `steep` | `geometry` | 11.90 (8.84–12.57) | 13.82 | 0.54 (0.44–4.63) | 3.13 |
| `steep` | `gated` | 5.95 (5.59–8.28) | 9.86 | 0.51 (0.43–4.60) | 1.38 |
| `bevel` | `detector` | 0.86 (0.69–0.86) | 1.00 | 0.37 (0.34–0.52) | 0.62 |
| `bevel` | `geometry` | 0.66 (0.61–0.73) | 0.98 | 0.90 (0.34–3.22) | 4.81 |
| `bevel` | `gated` | 0.70 (0.65–0.71) | 1.30 | 0.39 (0.31–0.46) | 1.64 |

Correlation of the shaft brightness with the model's visibility scalar, per
frame, for each seed (`results/exp15_kwave_visibility_3seeds.json`). On the
forward-model frames the measurement is a windowed maximum along the
centreline, which speckle and the crossing distractors can dominate, so only
the k-Wave column tests the law.

| regime | k-Wave, seeds 1 / 2 / 3 | synthetic, seeds 1 / 2 / 3 |
| --- | --- | --- |
| `oblique` | 0.85 / 0.69 / 0.75 | -0.07 / 0.40 / 0.62 |
| `exit_cv` | 0.98 / 0.99 / 0.98 | 0.95 / 0.97 / 0.96 |
| `dropout` | 0.98 / 0.99 / 0.99 | 0.92 / 0.97 / 0.95 |
| `bevel` | 0.90 / 0.80 / 0.77 | -0.14 / 0.53 / 0.75 |

Calibration on point targets (`--calib`): point-spread function at 12 mm depth
0.34 mm lateral x 0.17–0.25 mm axial (model: 0.35 x 0.20). Elevational
response at 12 mm, relative to in-plane:

| 0.0 mm | 0.5 mm | 1.0 mm | 1.5 mm | 2.0 mm |
| --- | --- | --- | --- | --- |
| 1.00 | 0.93 | 0.59 | 0.17 | 0.07 |

Gaussian fit sigma 0.85 mm (model: 0.60). Render for three seeds: 906
transmits, 604 of them new, 2.0 h of wall-clock fanned out on Modal GPUs;
tracking 4 min on CPU workers.

### Predicted against true tip visibility (the accuracy of the gate)

The gate relies on the model's belief about whether the tip is in the slab.
Measured against `tip_vis_gt` on forward-model frames, 50 frames each
(interactively, on the gated tracker; no script regenerates this table).

| regime | MAE | out-of-plane frames correctly identified |
| --- | --- | --- |
| `in_plane` | 0.079 | n/a (none) |
| `oblique` | 0.358 | **3 / 9** |
| `exit_cv` | 0.097 | 22 / 22 |
| `dropout` | 0.087 | 31 / 31 |

The prediction is reliable on `exit_cv` and `dropout` and poor on `oblique`,
consistent with F3b.

### Runtime with a region-of-interest crop

Cropping the render to the bounding box of the ROI mask
(`TrackerConfig.roi_mm`) is exact: the mask is zero outside the box, so the
rendered pixels agree bit for bit and the summed negative log-likelihood
differs by 2 ulps. It is worth 3.3x on the render and 2.3–3.1x per frame.
Measured end to end, 4 iterations, 4 threads (interactively; these timings are
not in `results/`):

| configuration | ms/frame | tip median (mm) |
| --- | --- | --- |
| no ROI, n_seg 20 | 457-496 | 0.48-0.50 |
| ROI 6 mm, n_seg 20 | 155-216 | 0.48-0.59 |
| ROI 4 mm, n_seg 8 | 68-91 | 0.73-0.82 |

That is about 5–6 Hz at unchanged accuracy, or about 12 Hz with the tip error
about 1.6x larger; 20 Hz is not reached on CPU. After the crop the render is
48% of an optimiser iteration and 44% is small-tensor work (about 350 of the
410 dispatches per iteration touch tensors of at most 180 elements).

---

# Method

## Forward model

Transducer coordinates in millimetres: `x` lateral, `y` depth (the beam
direction of a linear array), `z` elevational. The imaging plane is `z = 0`.

```
1.  condition_on_time(t)                -> K rank-1 needles in R^3      [library]
2.  Sigma <- Sigma + r^2 (I - d d^T)    -> K cylinders of radius r      [slice.py]
3.  condition_on_plane(z = 0)           -> K 2-D Gaussians + visibility [slice.py]
4.  x exp(-cos^2(psi) / 2 kappa^2)      -> the steep-angle dropout
5.  splat, combine by max               -> the B-mode envelope
6.  Rayleigh NLL                        -> the likelihood
```

Step 4 is the specular response: a shaft returns energy to the array at normal
incidence and reflects it away otherwise, so the response falls with the
insertion angle from the horizontal. `kappa = 0.5` puts the half-response near
36 deg. The Gaussian form in `cos(psi)` with a single width is a modelling
choice; the k-Wave simulation puts the 52 deg response at 0.23–0.47 of the
20 deg response, against 0.35 for this law (F18).

Step 5 combines the K sub-primitives by `max` and not by alpha compositing:
they sample one continuous reflector and are not K independent scatterers.
Compositing them would saturate the envelope and hide the amplitude effects
(specular dropout, out-of-plane fade) under study.

## Forward-model simulator

Static tissue clutter generated once per sequence, three needle-like linear
distractors, and multiplicative unit-mean Rayleigh speckle redrawn every frame.
Eight pre-insertion frames serve as the background reference, which a real
system also has. Regimes:

| regime | what it tests |
| --- | --- |
| `in_plane` | baseline; shaft in the plane throughout |
| `oblique` | tip leaves the slab while the mid-shaft stays visible |
| `exit_cv` | a dropout by constant-velocity relative motion, inside the model class |
| `dropout` | the sonographer's hand drifts, then corrects: outside the model class |
| `steep` | 52 deg insertion: geometrically visible, specularly faded |
| `bevel` | constant-curvature arc, R = 320 mm (18G in soft tissue): outside the model class |

## Baseline

The RANSAC 2-D line detector used for the bootstrap, re-run independently on
every frame and allowed to report `z = 0` and zero azimuth, which is all a 2-D
detector can report. Using one front end for both means that any difference is
attributable to the geometry and not to a better detector. All tip errors are
3-D and scored modulo the reflection of F8: of the estimated tip and its mirror
image, the one nearer to the truth is scored, and the axial, transverse and
elevational components are those of the same error vector
(`tracker.tip_error_components`). In result files written before this rule was
applied to the components (`exp13_clinical_sweep.json`,
`exp15_kwave_tracks*.json`, and the `summary` blocks derived from them) the
fields `axial_med`, `trans_med` and `elev_med` are components of the unmirrored
error and should not be used where the truth leaves the plane; `tip_med`,
`tip_p90`, `oop_med` are unaffected.

---

# Limitations

* **No real data.** The evaluation is on k-Wave frames, at three seeds and one
  scanner configuration. The runs on forward-model frames are consistency
  checks: the forward model is the model the tracker fits, apart from the two
  regimes outside the model class (`bevel`, `dropout`).
* **The simulated tissue is a simplification.** The forward-model frames have
  no depth-dependent gain, attenuation, reverberation or comet-tail artefacts.
  k-Wave has attenuation and scattering, with a blunt cylinder for the needle.
  F18 shows what the missing depth dependence costs.
* **The needle is rigid within each frame.** Only the quasi-static bevel arc is
  modelled, not whip or vibration during insertion.
* **One primitive, one needle.** No competing needles, guidewires or co-planar
  hardware.
* **The side of the plane is not determined** (F8), and the elevational part
  of the velocity is poorly determined (F19).
* **Several k-Wave measurements are at one seed**: the specular law, the
  point-spread function, the depth dependence and the steep diagnostic arms.
* **The angle and gauge grid is two seeds deep**, on forward-model frames.
  exp12 shows that the seed-to-seed spread on one cell can exceed the
  differences between adjacent cells, and F17b that one cell is not repeatable
  across machines to better than about 3 mm; the trends across an axis are
  monotone, large and stable. Two of the five axes `run_one` accepts, the
  elevational beam width and the imaging depth, are held at the probe's own
  values. Every cell is the `in_plane` regime with the angles and the shaft
  radius overridden, so the grid varies the pose and not the tissue.
* **`sig_endpoint = 0.25 mm` and `vis_floor = 0.1` were tuned on seed 1 of one
  regime** and then evaluated on ten seeds of six. That is not a held-out
  protocol, and the numbers of F10b should be read as indicative.
* **The reported covariance is over-confident** by an order of magnitude (F12).

## Licence

Apache License, Version 2.0; see `LICENSE` and `NOTICE`.

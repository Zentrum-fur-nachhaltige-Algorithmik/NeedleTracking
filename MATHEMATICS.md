# What mathematics is used, where, and how each finding depends on it

A companion to `README.md`. It answers three questions:

1. **What is Gr(2,4), in this application?** (§1)
2. **Which pieces of the `grassmann-gr24` library are called, and from where?**
   (§2, §3)
3. **How does each finding depend on the Gr(2,4) model class?** (§4)

Section 5 states which parts of the library are not used, and why.
(`grassmann-gr24` is the library of the `gr24-pipeline` repository; see the
README.) Findings are cited by the numbers of the README (F1–F19).

---

## 1. What Gr(2,4) is here

`Gr(2,4)` is the Grassmannian of 2-dimensional linear subspaces of `R^4`. The
application fixes what those four coordinates mean:

```
R^4 = (t, x, y, z)        time, and the three spatial axes of the transducer
```

Take a 2-plane through the origin of that `R^4` and slice it at a fixed time
`t = t0`. Generically the slice is a **line in `R^3`**. Let `t0` vary and the
line translates at **constant velocity**. That is the entire reason this space is
a candidate model for a needle:

> **One point of Gr(2,4) = one straight line in `R^3` moving at constant
> velocity.**

A needle shaft is straight, and over a short window its insertion is close to
constant-velocity, so a needle is a member of this model class (F1).

**Two refinements of that picture, both of which the code makes:**

**(a) It is the affine Grassmannian, not `Gr(2,4)` proper.** A linear 2-plane
contains the origin of `R^4`, which would pin the needle's world-line to the
spacetime origin. The library supports each Gaussian on `mu + E_{p,q}` with
`mu ∈ R^4` free (`grassmann/gaussian.py`, "AFFINE SUPPORT PLANE" in the module
docstring). So the model class is `Gr(2,4) × R^4`: `dim Gr(2,4) = 2(4−2) = 4`
for the plane, plus 4 for the anchor, plus 3 for the `2×2` covariance `Σ_k` —
the library's stated **11 geometric DOF**. The name "Gr(2,4)" is retained
throughout by convention; strictly, the plane through the origin is only the
*direction* part of the primitive.

(The tracker's packed state is also 11 numbers. The two counts coincide but
the coordinates are not the same; see §4, F11.)

**(b) It is the oriented Grassmannian.** The library realises
`G̃r(2,4) ≅ S² × S²` quaternionically, as

```
E_{p,q} = { z ∈ H : p z = z q },     p, q unit imaginary quaternions
```

so a primitive's plane is named by a pair of points on the 2-sphere
(`grassmann/grassmann.py`). The **antidiagonal** `p = −q` is excluded from the
chart. That exclusion has a concrete physical meaning here, which shows that
the chart is safe for this application:

```
c = p·q = (1 − |v_perp|²) / (1 + |v_perp|²)      so   c → −1  ⟺  |v_perp| → ∞
```

The excluded set is exactly **infinite transverse drift**. A needle's transverse
drift is millimetres per second, so the singular locus of the parameterisation is
far from the operating region. (The other singularity, F5, lies inside the
operating region; see §4.)

---

## 2. The four pieces of the library that are actually called

Of the 14 substantive modules in `grassmann-gr24`, exactly **four** are named
by the needle code (`gr24_needle/_lib.py`), and one of those four
(`jacobian`) is named but never referenced directly — it is only reached inside
`compute_derived`. (The library's own `__init__` loads every module, and
`jacobian.py` itself imports `projection.py`, so "not imported" below means
"never referenced or called from this repository", not "never loaded".)

| Library module | What it supplies | Reached from |
| --- | --- | --- |
| `grassmann.grassmann` | the `(p,q)` chart, `canonical_frame`, `dv_to_pq` | `geometry.py` |
| `grassmann.gaussian` | `GaussianParams`, `compute_derived`, `condition_on_time` | `geometry.py` |
| `grassmann.quaternion` | `imag`, `pure_imag` — packing helpers only | `geometry.py` |
| `grassmann.jacobian` | `jacobian_embed` (the `3×2` plane-embedding matrix) | indirect, inside `compute_derived` |

The ten unreferenced modules are listed in §5.

### 2.1 The `(d_hat, v_perp)` → `(p, q)` chart map

`grassmann/grassmann.py:dv_to_pq`, called once per frame from
`NeedleState.to_gaussian_params` (`geometry.py`):

```
v_perp ← v − (v·d̂) d̂                       strip the gauge direction
lam    ← 1 / sqrt(1 + |v_perp|²)
p_im   ← lam (d̂ − d̂ × v_perp)
q_im   ← lam (d̂ + d̂ × v_perp)
```

This is the correspondence between *a directed line with a transverse velocity*
and *a point of `S² × S²`*, the velocity chart of the library.

**How this is used.** The needle code goes *into*
`(p,q)` and never optimises in it. The tracker's free coordinates are

```
NeedleState.pack()  →  [ d̂ (3), v_perp (3), a (1), tip (3), log_amp (1) ]   (11 numbers)
                                                          — geometry.py
```

i.e. `(d̂, v_perp)` directly. The sphere-pair chart is a **transit format**
between our state and the library's `GaussianParams`, not the working chart of
the optimiser. Nothing is ever differentiated with respect to `p` or `q`.

### 2.2 The canonical frame and the embedding Jacobian

`grassmann/grassmann.py:canonical_frame` computes the four shorthands
`c = p·q`, `d = p + q`, `s = p × q`, `r = 1/sqrt(2(1+c))`, from which
`grassmann/jacobian.py:jacobian_embed` builds

```
J_embed = r [ d | −s ]          (3 × 2)
```

the spatial parts of the orthonormal basis `(ê1, ê2)` of the plane. This is the
one place where the specific *geometry* of `E_{p,q}` — not just its label — does
computational work: it is what turns a `2×2` covariance in plane coordinates
`(α, β)` into a `3×3` covariance in world space,

```
Σ_3D = J_embed Σ_k J_embedᵀ                (rank ≤ 2 by construction)
```

### 2.3 Time conditioning

`grassmann/gaussian.py:condition_on_time` — the Schur complement of the 4-D
Gaussian on `{t = t0}`:

```
V_3D(t0) = V_k + c_world · dt / Σ_tt
Σ_3D(t0) = Σ_3D − c_world c_worldᵀ / Σ_tt
```

The *operation* is textbook Gaussian conditioning and is not Grassmannian at
all. What Gr(2,4) contributes is the **structure of the object being
conditioned**: because the Gaussian is supported on a 2-plane, `Σ_3D` is rank ≤ 2,
and after conditioning it is **rank exactly 1**, the rank-1 collapse of the time
slice. That rank statement is a theorem about the model class, and §4 shows
which findings rest on it.

### 2.4 The `(σ_L, σ_t, a)` chart of `Σ_k` — ours, not the library's

`gr24_needle/geometry.py`, `sigma_k_from_chart`. This is the piece of
mathematics this study added, and it exists because of a property of the model
class:

> A Gr(2,4) primitive is a **line**, and a line is invariant under sliding along
> itself. So the axial insertion velocity of a needle, which is almost all of
> its motion, **is not in the `(p,q)` part of the parameterisation.**

Working the conditioning algebra through for
`Σ_k = [[s_aa, s_ab], [s_ab, s_bb]]` locates it in the off-diagonal channel:

```
Σ_3D(t0) = σ_L² d̂ d̂ᵀ ,        σ_L² = s_aa − s_ab²/s_bb
drift     = a d̂ + v_perp ,      a    = s_ab / (s_bb · lam)          ← axial speed
Σ_tt      = lam² s_bb
```

`chart_from_sigma_k` (`geometry.py`) reads those three quantities off a
given `Σ_k`, and `sigma_k_from_chart` (`geometry.py`) is the forward map,
returning the Cholesky factor `L` with `L Lᵀ = Σ_k` from `(σ_L, σ_t, a, lam)`:
`s_bb = σ_t²/lam²`, `s_ab = a σ_t²/lam`, `s_aa = σ_L² + a² σ_t²`. So the
tracker can carry `(σ_L, σ_t, a)` — a length, a time, and a speed — instead of
three abstract entries of a covariance. The pair is a bijection onto the
admissible set (`Σ_k` SPD iff `σ_L > 0`), asserted in
`tests/test_gr24_needle.py::test_chart_is_a_bijection`.

The natural count of a needle state from the primitive (direction, transverse
velocity, anchor, length) has no slot for the insertion speed. This chart
supplies it.

---

## 3. The per-frame pipeline, with call sites

One rendered ultrasound frame, from state to likelihood
(`gr24_needle/ultrasound.py`, `render`):

| # | Operation | Where | Is it Gr(2,4)? |
| --- | --- | --- | --- |
| 1 | `condition_on_time(t)` → K rank-1 needles in `R^3` | `geometry.py` → library | **Yes** — rank-1 is the model-class theorem |
| 2 | `Σ ← Σ + r²(I − d̂d̂ᵀ)` → K cylinders of radius `r` | `slice.py` | No — a physical lift, required by F5 |
| 3 | `condition_on_plane(z = 0)` → K 2-D Gaussians + visibility | `slice.py` | No — a second Schur complement, generic |
| 4 | `× exp(−cos²ψ / 2κ²)` → specular dropout | `ultrasound.py` | No — acoustics |
| 5 | splat, combine by `max` (not alpha-compositing) | `ultrasound.py` | No |
| 6 | Rayleigh NLL → the likelihood | `ultrasound.py` | No — speckle statistics |

Steps 2–6 are the same regardless of how step 1 produced its mean and
covariance. The two evaluations of the time slice compared in F16, the library
path and `condition_on_time_direct`, therefore differ in step 1 only.

The extrapolation-horizon test is separate and uses the model class directly:

| Operation | Where | Is it Gr(2,4)? |
| --- | --- | --- |
| best-fitting affine 2-plane to a spacetime point cloud, by SVD | `chainfit.py`, `fit_2plane` | **Yes** — this *is* the membership test |

`fit_2plane` is a total-least-squares fit of a 2-plane to points in `R^4`. It
is the most directly Grassmannian computation in the repository and it contains
no Grassmannian machinery: the question whether a needle is a Gr(2,4) primitive
is the question whether its annotated spacetime points lie on a 2-plane in
`R^4`, and it is answered by a singular value decomposition.

---

---

## 4. How each finding depends on the model class

Each finding is classified by what it rests on.

### A. Statements about the model class

These are statements about membership in the space of affine 2-planes in
spacetime, and about where in its parameterisation each physical quantity sits.

- **F1. A needle inserted along its own axis is exactly one primitive, and its
  insertion speed is the off-diagonal entry `s_ab`.** Checked against the
  library over 400 random configurations: axial and transverse drift to
  `6e-14`, rank-1 ratio `1.1e-16` at the median (exp1.1).
- **F4. A 3-segment chain models a bevel-curved needle to 0.09 mm.** Measured
  as the residual of a 2-plane fit per segment, that is, as a distance from the
  model class (exp4, `chainfit.py`).
- **F15. The extrapolation horizon.** The same 2-plane fit, extrapolated: the
  horizon is the time over which the fitted plane keeps predicting.

### B. Consequences of the Gaussian-on-a-2-plane construction

The construction supplies a rank structure, and these findings are consequences
of it.

- **F5. The plane conditioning is singular on the raw primitive.**
  `Σ_3D(t0)` has rank 1, so the conditioning denominator
  `n^T Σ n = σ_L²(n·d̂)²` vanishes whenever the shaft lies in the imaging
  plane, the configuration in which a needle tracker spends most of its time.
  This makes the radius lift of step 2 a prerequisite (`slice.py` module
  docstring; exp1.4).
- **F6. Recovering `σ_L` is a cancellation.** `σ_L²` is recovered as
  `s_aa − s_ab²/s_bb`, a difference of two nearly equal numbers, the larger of
  which exceeds the result by the factor `1 + (a σ_t / σ_L)²`. The structure
  comes from the chart, which comes from the conditioning algebra.
  Consequently the tracker works in float64 and re-anchors the primitive at
  every frame.
- **F2, F3. The second Schur complement is exact, and in the forward model the
  visibility scalar is the brightness.** The conditioning operation is generic.
  The visibility has its meaning because the conditioned object is exactly a
  rank-1 needle along `d̂`, so the conditional mass is the in-plane mass of the
  shaft.

### C. Properties of the state space and the rendering map

These follow from the assumptions of the model (a straight shaft at constant
velocity, a fixed imaging plane, and the way the rendering map depends on the
elevational coordinate). The primitive supplies the coordinates in which they
are stated; the arguments are elementary once the coordinates are in place.

- **F7. A single plane crossing.** Position is affine in `t`, the defining
  property of a 2-plane in spacetime (`slice.py`, `plane_crossing_times`).
- **F8. The rendering map does not distinguish the two sides of the plane.**
  This is a symmetry of the rendering map. Mirroring the state by
  `M = diag(1, 1, −1)` sends `mu → M mu` and `Σ → M Σ M` while the probe normal
  `n` stays fixed, so the out-of-plane residual changes sign, `e → −e`. Every
  quantity that reaches the image depends on `e` only through `e²` (`log_mass`
  and `vis` in `slice.py`) or is `M`-invariant (`mu2` and `cov2` are taken in
  the basis `(u1, u2)`, which `M` fixes; the specular term contracts `d̂` with
  the beam direction, whose `z` component is zero). The rendered frame is
  therefore identical, which
  `tests/test_gr24_needle.py::test_forward_model_is_reflection_invariant`
  asserts.
- **F9. Distance from the plane and gain.** `|z|` enters only through the
  visibility, which multiplies the amplitude.
- **F11. A frame at its anchor time determines six of eleven coordinates.** The
  eleven are the packed tracker state (`geometry.py`, `pack`), not the
  library's 11 degrees of freedom. The result is a rank analysis of an
  observed-information matrix (`tracker.py`).
- **F14. The `1/sin(azimuth)` lever.** Trigonometry of a line meeting a plane.

### D. Measurements

- **F18** (the k-Wave evaluation) and **F10, F10b, F12, F17, F17b** (runs of
  the tracker) are empirical.
- **F16. The two evaluations of the time slice.** `condition_on_time_direct`
  (`geometry.py`) writes the conditioned mean and covariance from the explicit
  formula of F1 in place of the path `dv_to_pq → compute_derived →
  condition_on_time`. It agrees with the library path to better than `1e-10`
  on the covariance, and exactly on the mean and amplitude, over 300 random
  states at the anchor time, the only time at which the tracker evaluates it
  (`tests/test_gr24_needle.py::test_direct_slice_matches_the_library_at_the_anchor`),
  and the tracker's estimates with the two evaluations differ by less than the
  seed-to-seed spread in all six regimes. The two are evaluations of the same
  model; §5 explains why they agree.

**In summary.** Gr(2,4) is the model class of the tracker, with a theorem
attached: it says what a needle is, and that its time slice has rank 1. That
theorem leads to the two structural findings (F5, F6) that shaped the
implementation, and the state space and the rendering map built on it give the
properties of group C. The tracker can evaluate the time slice from the
explicit formula of F1, which is itself the time slice of the primitive.

---

## 5. What is not used, and why the two evaluations agree

Ten of the fourteen substantive library modules are not referenced:

```
projection.py      rasterizer.py   fast_rasterizer.py   density_control.py
losses.py          training.py     trainable.py*        triangulation.py
initialization.py  synthetic.py
```

`*` `trainable.py` is imported once, in `exp1_geometry.py`, only to read the
library's default dtype for F6. (`quaternion.py` is used, but only for
`imag`/`pure_imag` packing.)

The omission that matters is **`projection.py`**. In the library's original
setting, novel-view synthesis from video, the Jacobian of interest is

```
J_full = [ J_persp ∘ J_embed ]        (jacobian.py module docstring)
         [ J_time            ]
```

`J_embed` composes with the perspective projection to give an analytic
screen-space Jacobian, which makes the primitive differentiable and fast
through a camera.

**Ultrasound has no perspective projection.** A B-mode image is a slice and
not a view: the imaging plane is `z = 0` in transducer coordinates, and the
operation on the primitive is conditioning, not projection. `J_persp` does not
appear. What the tracker takes from the primitive is the model class and its
rank theorem (§4, groups A and B), and the time slice, which has the closed
form of F1. This is why the library path and the explicit formula give the
same estimates (F16).

---

## Appendix: how to check any of this

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests -q     # 20 tests
cd experiments && export PYTHONPATH=..
../.venv/bin/python exp1_geometry.py      # F1 against the library; the singularity of F5; F6
../.venv/bin/python exp4_chain_horizon.py # fit_2plane: the model-class membership test
```

`tests/test_gr24_needle.py::test_chart_is_a_bijection` asserts §2.4;
`::test_forward_model_is_reflection_invariant` asserts F8;
`::test_direct_slice_matches_the_library_at_the_anchor` asserts the equivalence
of F16, whose ten-seed comparison is in `results/exp12_fanout.json`.

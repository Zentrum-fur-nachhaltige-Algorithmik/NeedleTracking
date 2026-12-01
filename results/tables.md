### Tracking (exp3)

Median / p90 3-D tip error in mm, over 50 frames at 20 fps. Both methods use the same 2-D front end; errors are scored modulo the reflection of F8. "tip out of plane" restricts to frames where the tip itself is outside the elevational slab.

| regime | frames w/ tip out of plane | 2-D detector, all | Gr(2,4), all | 2-D detector, tip out | Gr(2,4), tip out | dir err (deg) base / model |
| --- | --- | --- | --- | --- | --- | --- |
| `in_plane` | 0 | 0.23 / 0.57 | 0.38 / 4.83 | n/a | n/a | 0.10 / 0.24 |
| `oblique` | 9 | 0.78 / 4.98 | 2.93 / 9.23 | 5.31 / 7.65 | 9.54 / 10.22 | 4.29 / 0.71 |
| `exit_cv` | 22 | 1.22 / 14.82 | 1.59 / 7.60 | 10.10 / 17.85 | 6.57 / 8.01 | 1.80 / 0.56 |
| `dropout` | 31 | 3.32 / 8.86 | 3.17 / 5.39 | 5.21 / 9.21 | 3.60 / 5.22 | 59.11 / 2.24 |
| `steep` | 0 | 0.29 / 1.27 | 0.45 / 2.56 | n/a | n/a | 0.42 / 0.38 |
| `bevel` | 0 | 0.47 / 0.73 | 0.89 / 2.86 | n/a | n/a | 2.72 / 2.73 |

### Ablations, on `oblique` (exp3)

| configuration | tip3d median (mm) | p90 | direction median (deg) |
| --- | --- | --- | --- |
| rayleigh + bg + calibrated amp | 0.43 | 3.46 | 0.58 |
| l2 instead of rayleigh | 0.39 | 1.28 | 8.13 |
| amplitude from bootstrap fit | 0.40 | 2.95 | 0.52 |
| amplitude left free | 0.47 | 3.55 | 0.50 |
| no background model | 8.03 | 12.62 | 64.11 |

### Over 10 seeds (exp12)

The same comparison as above with the single-seed limitation removed: 6 regimes x 10 clutter seeds x 5 methods = 300 independent tracks, run on CPU workers (local; 240 of them in 8834 s). `direct` is `geometry` with the Gr(2,4) round trip replaced by F1's closed form; `fused` adds the detector endpoint as an axial observation; `gated` weights that observation by the model's predicted tip visibility.

Median across seeds of the per-run median tip error, with the inter-quartile spread across seeds and the worst seed:

| regime | method | tip med | IQR | worst seed | out-of-plane med |
| --- | --- | --- | --- | --- | --- |
| `in_plane` | detector | 0.26 | 0.04 | 0.29 | — |
|  | geometry | 0.44 | 1.13 | 3.43 | — |
|  | direct | 0.49 | 1.12 | 4.44 | — |
|  | fused | 0.33 | 0.18 | 0.60 | — |
|  | gated | 0.35 | 0.14 | 0.59 | — |
| `oblique` | detector | 0.84 | 0.09 | 0.88 | 5.56 |
|  | geometry | 0.96 | 2.12 | 3.02 | 5.80 |
|  | direct | 0.90 | 1.55 | 2.98 | 7.09 |
|  | fused | 0.80 | 0.37 | 1.33 | 3.11 |
|  | gated | 0.79 | 0.59 | 1.91 | 2.33 |
| `exit_cv` | detector | 1.31 | 0.68 | 2.04 | 9.07 |
|  | geometry | 0.91 | 2.63 | 5.65 | 3.15 |
|  | direct | 0.98 | 2.66 | 5.65 | 3.43 |
|  | fused | 0.82 | 0.60 | 2.34 | 7.23 |
|  | gated | 0.76 | 1.30 | 2.86 | 4.71 |
| `dropout` | detector | 4.83 | 2.45 | 8.24 | 8.57 |
|  | geometry | 2.96 | 1.33 | 5.65 | 3.10 |
|  | direct | 2.61 | 0.96 | 5.47 | 2.86 |
|  | fused | 4.58 | 2.91 | 7.32 | 6.52 |
|  | gated | 2.77 | 1.90 | 5.05 | 5.00 |
| `steep` | detector | 0.26 | 0.08 | 0.38 | — |
|  | geometry | 0.48 | 0.29 | 17.70 | — |
|  | direct | 0.47 | 0.27 | 17.68 | — |
|  | fused | 0.44 | 0.04 | 7.92 | — |
|  | gated | 0.45 | 0.03 | 0.46 | — |
| `bevel` | detector | 0.47 | 0.03 | 0.50 | — |
|  | geometry | 0.40 | 0.86 | 3.47 | — |
|  | direct | 0.37 | 0.74 | 3.43 | — |
|  | fused | 0.33 | 0.06 | 0.40 | — |
|  | gated | 0.33 | 0.04 | 0.40 | — |

### Runtime (exp5)

Pure PyTorch, float64, CPU, 4 threads, 192x225 image.

| optimiser iters / frame | ms / frame | tip3d median (mm) | p90 |
| --- | --- | --- | --- |
| 4 | 382 | 0.64 | 1.18 |
| 8 | 698 | 0.41 | 0.80 |
| 16 | 1364 | 0.42 | 0.86 |
| 32 | 2779 | 0.41 | 0.86 |
| 64 | 5323 | 0.27 | 0.79 |

Cheapest configuration that still tracks: **4 iterations, 382 ms/frame** — 7.6x short of a 20 Hz budget and 22.9x short of 60 Hz.

### Single-frame observability (exp6.1)

| frame | t (s) | null directions | condition number | softest direction |
| --- | --- | --- | --- | --- |
| 2 | 0.10 | 5 of 11 | 1.65e+03 | `tip_z`=0.57, `log_amp`=0.56, `d_x`=0.52 |
| 9 | 0.45 | 5 of 11 | 2.84e+03 | `tip_z`=0.91, `log_amp`=0.34, `tip_x`=0.22 |
| 19 | 0.95 | 6 of 11 | 6.90e+03 | `tip_z`=0.98, `tip_x`=0.17, `tip_y`=0.08 |
| 29 | 1.45 | 4 of 11 | 5.66e+04 | `d_x`=0.72, `tip_z`=0.64, `d_y`=0.21 |

### Laplace covariance calibration (exp6.2)

| coord | RMS error (mm) | reported sd (mm) | over-confidence |
| --- | --- | --- | --- |
| `tip_x` | 0.447 | 0.0251 | 18x |
| `tip_y` | 0.179 | 0.0154 | 12x |
| `tip_z` | 0.515 | 0.0258 | 20x |

### Error decomposed in the shaft frame (exp11)

| regime | seed | axial med (mm) | transverse med | elevational med | worst frame | % axial at worst |
| --- | --- | --- | --- | --- | --- | --- |
| `in_plane` | 1 | 0.40 | 0.02 | 0.07 | 5.33 mm at 1.90 s | 100% |
| `in_plane` | 2 | 0.31 | 0.04 | 0.08 | 1.77 mm at 0.95 s | 100% |
| `in_plane` | 3 | 0.76 | 0.04 | 0.09 | 3.55 mm at 0.95 s | 100% |
| `bevel` | 1 | 0.59 | 0.13 | 0.08 | 3.27 mm at 1.70 s | 99% |
| `bevel` | 2 | 0.29 | 0.08 | 0.03 | 2.15 mm at 1.00 s | 100% |
| `bevel` | 3 | 0.41 | 0.14 | 0.06 | 3.64 mm at 1.95 s | 100% |

### Amplitude ablation at azimuth 0, where the degeneracy is live (exp10)

| regime | amplitude | tip3d med (mm) | p90 | dir med (deg) | amp est |
| --- | --- | --- | --- | --- | --- |
| `in_plane` | calibrated (offline) | 0.30 | 0.75 | 0.34 | 0.92 |
| `in_plane` | fitted once at bootstrap | 0.41 | 0.68 | 0.48 | 1.43 |
| `in_plane` | left free every frame | 0.42 | 1.43 | 0.49 | 0.63 |
| `exit_cv` | calibrated (offline) | 0.30 | 0.39 | 0.44 | 0.92 |
| `exit_cv` | fitted once at bootstrap | 0.55 | 1.59 | 0.16 | 0.43 |
| `exit_cv` | left free every frame | 0.39 | 1.62 | 0.44 | 0.45 |

### Tip-extrapolation lever (exp9.1)

| azimuth | 1/sin(eps) | tip err from 0.1 mm in z | tip err from 0.5 deg |
| --- | --- | --- | --- |
| 1.0 deg | 57.3x | 5.73 mm | 10.00 mm |
| 2.0 deg | 28.7x | 2.87 mm | 5.00 mm |
| 4.5 deg | 12.7x | 1.27 mm | 2.22 mm |
| 10.0 deg | 5.8x | 0.58 mm | 0.99 mm |
| 20.0 deg | 2.9x | 0.29 mm | 0.48 mm |
| 45.0 deg | 1.4x | 0.14 mm | 0.17 mm |

### Out-of-plane identifiability (exp7.3)

| azimuth | true \|z\| (mm) | \|z\| est, amplitude free | amplitude est | \|z\| est, amplitude calibrated |
| --- | --- | --- | --- | --- |
| 0.0 deg | 0.40 | 0.00 | 0.78 | 0.40 |
| 0.0 deg | 1.00 | 0.20 | 0.34 | 1.00 |
| 0.0 deg | 1.80 | 1.60 | 0.46 | 1.80 |
| 4.5 deg | 0.40 | 0.40 | 0.94 | 0.40 |
| 4.5 deg | 1.00 | 1.00 | 0.94 | 1.00 |
| 4.5 deg | 1.80 | 1.80 | 0.94 | 1.80 |

Mean \|z\| error: free amplitude **0.47 mm** with the shaft parallel to the plane vs **0.00 mm** oblique; calibrated amplitude **0.00 mm** throughout.

### The clinical sweep (exp13)

300 independent tracks (0 failures) on the `in_plane` regime, a grid over inclination (deg) x azimuth (deg) x shaft radius (mm) x 2 clutter seeds x 3 methods. Median across seeds of the per-run median 3-D tip error, in mm.

**By inclination (deg)** (marginal: median over every other axis)

| method | 10 | 20 | 30 | 40 | 52 |
| --- | --- | --- | --- | --- | --- |
| `detector` | 1.35 | 1.11 | 1.18 | 1.12 | 1.78 |
| `gated` | 1.20 | 1.11 | 1.20 | 0.71 | 1.05 |
| `geometry` | 1.13 | 1.79 | 1.12 | 1.08 | 0.94 |

**By azimuth (deg)** (marginal: median over every other axis)

| method | 0 | 2 | 5 | 10 | 20 |
| --- | --- | --- | --- | --- | --- |
| `detector` | 0.19 | 0.49 | 1.28 | 4.78 | 8.89 |
| `gated` | 0.32 | 0.41 | 0.91 | 4.05 | 6.76 |
| `geometry` | 0.36 | 0.43 | 1.12 | 3.70 | 7.49 |

**By shaft radius (mm)** (marginal: median over every other axis)

| method | 0.35 | 0.64 |
| --- | --- | --- |
| `detector` | 1.34 | 1.08 |
| `gated` | 1.63 | 0.63 |
| `geometry` | 1.80 | 0.59 |

`geometry` beats `detector` in **28 of 50** cells of the full crossing; the largest win is 4.5x and the largest loss 3.0x.

Usable azimuth envelope — the largest azimuth whose median tip error is still under each tolerance:

| method | < 1 mm | < 2 mm | < 5 mm |
| --- | --- | --- | --- |
| `detector` | 2 deg | 5 deg | 10 deg |
| `gated` | 5 deg | 5 deg | 10 deg |
| `geometry` | 2 deg | 5 deg | 10 deg |

### Extrapolation horizons (exp4.4)

R = 320 mm, 0.25 mm annotation noise, 1 s fit window, K = 3:

| | 1 mm tolerance | 2 mm tolerance |
| --- | --- | --- |
| shaft horizon | 1.85 s | 3.05 s |
| **tip** horizon | 0.85 s | 2.55 s |
| measured dropout | 1.55 s | |

The verdict row is a single annotation-noise draw (seed 0). The 8-seed median for the same setting (exp4.3):

| | 1 mm tolerance | 2 mm tolerance |
| --- | --- | --- |
| shaft horizon | 1.85 s | 3.00 s |
| **tip** horizon | 1.40 s | 2.85 s |

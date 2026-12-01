"""gr24_needle -- applying the Gr(2,4) moving-line primitive to needle tracking.

Needle-tracking code built on the Gr(2,4) moving-line primitive of the
`grassmann-gr24` library.  Everything geometric goes through that library;
this package adds only what needle tracking needs on top of it:

  * geometry.py   -- the (sigma_L, sigma_t, a) chart: a needle that slides
                     along its own axis, which the raw Sigma_k chart hides.
  * slice.py      -- the SECOND Schur complement: conditioning the time-sliced
                     primitive on the 2-D ultrasound imaging plane.
  * ultrasound.py -- B-mode forward model (specular angular response,
                     Rayleigh speckle likelihood).
  * simulate.py   -- synthetic insertion sequences with ground truth.
  * tracker.py    -- warm-started MAP tracker + Laplace covariance.
  * chainfit.py   -- the extrapolation-horizon test (K-segment TLS, offline).
"""
from . import geometry, slice, ultrasound, simulate, tracker, chainfit  # noqa: F401

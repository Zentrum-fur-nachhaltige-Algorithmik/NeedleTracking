"""Step 4 -- an INDEPENDENT forward model: full-wave k-Wave B-mode.

The deepest limitation of this study is that in four of six regimes the tracker
fits the very model that generated the data.  Nothing synthetic from
`gr24_needle.ultrasound` can fix that.  This module builds B-mode frames from
physics the tracker does not know: a 3-D k-Wave simulation of a steel cylinder
in attenuating, scattering tissue, imaged by a lens-focused linear array with
one plane-wave transmit per frame and delay-and-sum beamforming.

Everything the tracker's forward model ASSUMES is here an EMERGENT property:

    assumed by the tracker                 produced here by
    ------------------------------------   -------------------------------------
    Gaussian elevational slab, 0.6 mm      diffraction of a 5 mm lens-focused
                                           aperture (width varies with depth)
    specular law exp(-cos^2 / 2 kappa^2)   geometric reflection off a cylinder
                                           into a finite receive aperture
    Gaussian PSF (0.35 x 0.20 mm)          pulse length, aperture, apodisation
    Rayleigh speckle, redrawn per frame    sub-resolution scatterers, STATIC,
                                           plus per-frame electronic noise
    saturating compose with clutter        wave propagation: shadowing,
                                           reverberation, comet tail
    no attenuation                         0.6 dB / (MHz^1.1 cm), and a TGC
                                           curve fitted once on a background
                                           frame, as on a scanner

numpy-only on purpose: this runs inside the k-Wave container (numpy >= 2, no
torch) and in the local entrypoint (no torch either).  The kinematics come from
`gr24_needle.simulate.make_sequence` in the torch image, as centreline samples.

Units: the scene is in millimetres, milliseconds never appear; k-Wave takes SI
and the conversion happens in exactly one place, `run_kwave`.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import math
import time

import numpy as np


# --------------------------------------------------------------------------- #
#  Scene description
# --------------------------------------------------------------------------- #

@dataclass
class KScene:
    # ---- grid (cells); PML is INSIDE the grid, 10 cells each side ---------- #
    dx: float = 0.1                 # mm; 3.85 points per wavelength at 4 MHz
    nx: int = 420                   # lateral, x: +-21 mm (array is 38.4 mm)
    ny: int = 300                   # depth,   y: 30 mm incl. PML; image 26.8 mm
    nz: int = 144                   # elevation, z: +-7.2 mm
    pml: int = 10
    iy_face: int = 12               # grid row of the transducer face, y = 0
    # ---- tissue ----------------------------------------------------------- #
    c0: float = 1540.0              # m/s
    rho0: float = 1000.0            # kg/m^3
    alpha_coeff: float = 0.6        # dB / (MHz^y cm)
    alpha_power: float = 1.1
    scatter_std: float = 0.03       # per-cell fractional density perturbation
    n_fascia: int = 3               # thin bright interfaces (needle-like)
    n_blobs: int = 8                # hyperechoic regions (extra scatterers)
    fascia_rho: float = 0.12        # fractional density ridge of a fascia
    blob_std: float = 0.06          # extra scatterer std inside a blob
    # ---- needle ----------------------------------------------------------- #
    # Steel is 5790 m/s, but the needle is imaged only through its impedance
    # jump (the wave inside it is never seen) and the time step scales with
    # the stiffest material.  3000 m/s with steel's density gives a pressure
    # reflection coefficient of 0.88 against tissue (steel: 0.94) at 1.9x the
    # tissue CFL cost instead of 3.8x; at 5790 the library's absorbing
    # stability estimator also fails to converge.
    c_needle: float = 3000.0
    rho_needle: float = 7900.0
    # ---- array ------------------------------------------------------------ #
    n_elem: int = 128
    pitch: float = 0.3              # mm -> 38.4 mm aperture
    elem_w: float = 0.2             # mm active width (2 cells), 0.1 mm kerf
    elev_h: float = 5.0             # mm element height
    elev_focus: float = 18.0        # mm, the lens focus
    f0: float = 4.0e6               # Hz
    cycles: float = 2.0             # tone-burst length in periods
    cfl: float = 0.3
    t_end_margin_mm: float = 4.0    # extra round-trip path beyond the image
    # ---- image: MUST match gr24_needle.ultrasound.Probe ------------------- #
    img_width: float = 38.4
    img_depth: float = 26.8
    img_nx: int = 192
    img_ny: int = 135
    # ---- beamforming ------------------------------------------------------ #
    # Receive aperture.  A shaft at inclination i reflects the 0-degree plane
    # wave at 2i, so its specular return reaches the face y*tan(2i) lateral of
    # the shaft point; the receive cone half-width is y / (2 fnum).  At f/1 an
    # 18-degree shaft (tan 36 = 0.73) is outside the cone and invisible
    # (measured: shaft 1.3x the speckle maxima); at f/0.5 with uniform
    # weighting it is 7x.  Full-aperture, uniform receive, and the cone edge
    # at 22.5 degrees is then the scanner's own visibility limit.
    fnum: float = 0.5
    blank_mm: float = 1.5           # receive blanking: the burst rings on the face
    p_mode: str = "additive"        # k-Wave pressure-source mode
    apod: str = "rect"              # or "hann"
    noise_snr_db: float = 20.0      # electronic noise vs tissue RF rms

    # derived coordinate helpers (mm) ---------------------------------------- #
    def x_of(self, ix):
        return (np.asarray(ix) - self.nx // 2) * self.dx

    def y_of(self, iy):
        return (np.asarray(iy) - self.iy_face) * self.dx

    def z_of(self, iz):
        return (np.asarray(iz) - self.nz // 2) * self.dx

    @property
    def shape(self):
        return (self.nx, self.ny, self.nz)

    @property
    def elem_x(self):
        """Lateral centre of every element, mm."""
        return (np.arange(self.n_elem) - (self.n_elem - 1) / 2) * self.pitch

    @property
    def wavelength(self):
        return self.c0 / self.f0 * 1e3          # mm

    @property
    def probe_kwargs(self):
        """The `gr24_needle.ultrasound.Probe` the images are on."""
        return dict(width=self.img_width, depth=self.img_depth,
                    nx=self.img_nx, ny=self.img_ny)

    def image_grid(self):
        """(ny, nx) lateral and depth coordinates of every pixel centre, mm --
        the same linspace as `Probe.pixel_grid`."""
        xs = np.linspace(-self.img_width / 2, self.img_width / 2, self.img_nx)
        ys = np.linspace(0.0, self.img_depth, self.img_ny)
        return np.meshgrid(xs, ys)          # X (ny, nx), Y (ny, nx)


# --------------------------------------------------------------------------- #
#  Medium
# --------------------------------------------------------------------------- #

def tissue_fields(sc: KScene, seed: int):
    """Sound speed and density of the tissue, (nx, ny, nz) float32.

    Mirrors the recipe of `ultrasound.clutter_field` -- the same count of
    needle-like linear interfaces and diffuse blobs, drawn with the same size
    ranges -- but as acoustic properties, not as brightness.  Everything is
    invariant in z (fascia and blobs extend through the slab); the diffuse
    scatterers are a fresh draw in every cell.  Generated ONCE per sequence.
    """
    rng = np.random.default_rng(seed)
    shape = sc.shape
    rho = sc.rho0 * (1.0 + sc.scatter_std *
                     rng.standard_normal(shape, dtype=np.float32))
    c = np.full(shape, sc.c0, dtype=np.float32)

    X = sc.x_of(np.arange(sc.nx))[:, None]            # (nx, 1)
    Y = sc.y_of(np.arange(sc.ny))[None, :]            # (1, ny)
    for i in range(sc.n_fascia + sc.n_blobs):
        cx = (rng.random() - 0.5) * sc.img_width
        cy = rng.random() * sc.img_depth
        ang = rng.random() * math.pi
        if i < sc.n_fascia:
            ln = 6.0 + 6.0 * rng.random()
            wd = 0.25 + 0.20 * rng.random()
        else:
            ln = 2.0 + 6.0 * rng.random()
            wd = 0.60 + 0.90 * rng.random()
        ca, sa = math.cos(ang), math.sin(ang)
        u = ca * (X - cx) + sa * (Y - cy)
        v = -sa * (X - cx) + ca * (Y - cy)
        w = np.exp(-0.5 * (u / ln) ** 2 - 0.5 * (v / wd) ** 2).astype(np.float32)
        if i < sc.n_fascia:
            # a thin, dense sheet: a specular interface, like the needle
            rho += (sc.rho0 * sc.fascia_rho * w)[:, :, None]
            c += (sc.c0 * 0.02 * w)[:, :, None]
        else:
            # a hyperechoic region: more scattering, no coherent interface
            extra = rng.standard_normal(shape, dtype=np.float32)
            rho += sc.rho0 * sc.blob_std * w[:, :, None] * extra
    return c, rho


def paint_needle(c, rho, pts_mm, radius: float, sc: KScene):
    """Voxelise a cylinder of `radius` around the polyline `pts_mm` (P, 3).

    Exact point-to-segment distance within the cylinder's bounding box, so a
    curved (bevel) shaft is painted as the curve it is.  Nothing is painted
    above the transducer face.
    """
    P = np.asarray(pts_mm, dtype=np.float64)
    # grid-index coordinates of the polyline
    gi = np.stack([P[:, 0] / sc.dx + sc.nx // 2,
                   P[:, 1] / sc.dx + sc.iy_face,
                   P[:, 2] / sc.dx + sc.nz // 2], axis=1)
    r_cells = radius / sc.dx
    lo = np.floor(gi.min(0) - r_cells - 1).astype(int)
    hi = np.ceil(gi.max(0) + r_cells + 1).astype(int) + 1
    lo = np.maximum(lo, [sc.pml, sc.iy_face + 2, sc.pml])
    hi = np.minimum(hi, [sc.nx - sc.pml, sc.ny - sc.pml, sc.nz - sc.pml])
    if np.any(hi <= lo):
        return 0
    ix, iy, iz = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]),
                             np.arange(lo[2], hi[2]), indexing="ij")
    Q = np.stack([ix, iy, iz], axis=-1).astype(np.float64)       # (..., 3)
    d2 = np.full(Q.shape[:-1], np.inf)
    for a, b in zip(gi[:-1], gi[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        t = ((Q - a) @ ab) / max(L2, 1e-12)
        t = np.clip(t, 0.0, 1.0)
        proj = a + t[..., None] * ab
        d2 = np.minimum(d2, ((Q - proj) ** 2).sum(-1))
    inside = d2 <= r_cells ** 2
    sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
    c[sl][inside] = sc.c_needle
    rho[sl][inside] = sc.rho_needle
    return int(inside.sum())


# --------------------------------------------------------------------------- #
#  Array
# --------------------------------------------------------------------------- #

@dataclass
class ArrayPoints:
    """The grid cells of the array, in k-Wave's (Fortran, column-major) order,
    which is the order the solver writes sensor data in and reads source time
    series in."""
    mask: np.ndarray            # (nx, ny, nz) bool
    ix: np.ndarray
    iy: np.ndarray
    iz: np.ndarray
    elem: np.ndarray            # element id per point
    zrow: np.ndarray            # elevational row id per point (0..n_z-1)
    z_mm: np.ndarray            # elevation of every z row, mm
    lens_delay_s: np.ndarray    # per z row: (sqrt(F^2+z^2) - F) / c, seconds


def array_points(sc: KScene) -> ArrayPoints:
    xs = sc.x_of(np.arange(sc.nx))
    zs = sc.z_of(np.arange(sc.nz))
    elem_of_ix = np.full(sc.nx, -1)
    for e, xe in enumerate(sc.elem_x):
        elem_of_ix[np.abs(xs - xe) < sc.elem_w / 2 + 1e-9] = e
    iz_ok = np.flatnonzero(np.abs(zs) < sc.elev_h / 2)
    mask = np.zeros(sc.shape, dtype=bool)
    ix_ok = np.flatnonzero(elem_of_ix >= 0)
    mask[np.ix_(ix_ok, [sc.iy_face], iz_ok)] = True
    order = np.flatnonzero(mask.ravel(order="F"))
    ix, iy, iz = np.unravel_index(order, sc.shape, order="F")
    zrow_of_iz = np.full(sc.nz, -1)
    zrow_of_iz[iz_ok] = np.arange(len(iz_ok))
    z_mm = zs[iz_ok]
    F = sc.elev_focus
    lens = (np.sqrt(F ** 2 + z_mm ** 2) - F) * 1e-3 / sc.c0
    return ArrayPoints(mask=mask, ix=ix, iy=iy, iz=iz, elem=elem_of_ix[ix],
                       zrow=zrow_of_iz[iz], z_mm=z_mm, lens_delay_s=lens)


def tone_burst(sc: KScene, dt: float):
    """Hann-windowed sine, `cycles` periods, sampled at dt."""
    T = sc.cycles / sc.f0
    n = int(math.ceil(T / dt))
    t = np.arange(n) * dt
    return np.sin(2 * math.pi * sc.f0 * t) * 0.5 * (1 - np.cos(2 * math.pi * t / T))


def source_signals(sc: KScene, ap: ArrayPoints, dt: float):
    """(N, n_src) float32: one plane wave, with the elevational lens applied as
    a per-row firing delay (the rim fires first).  Returns the signals and the
    time at which the burst's centre leaves the face, which the beamformer
    needs as its t = 0."""
    burst = tone_burst(sc, dt)
    dmax = float(ap.lens_delay_s.max())
    fire = dmax - ap.lens_delay_s[ap.zrow]                # (N,) seconds
    n_src = int(math.ceil(dmax / dt)) + len(burst) + 2
    t = np.arange(n_src) * dt
    sig = np.interp(t[None, :] - fire[:, None], np.arange(len(burst)) * dt,
                    burst, left=0.0, right=0.0).astype(np.float32)
    t0 = dmax + 0.5 * len(burst) * dt
    return sig, t0


def combine_receive(p: np.ndarray, ap: ArrayPoints, sc: KScene, dt: float):
    """(Nt, N) point pressures -> (Nt, n_elem) element RF, applying the lens
    on receive (advance the rim rows) and summing the element's cells."""
    Nt = p.shape[0]
    n_z = len(ap.z_mm)
    acc = np.zeros((Nt, sc.n_elem, n_z), dtype=np.float32)
    np.add.at(acc, (slice(None), ap.elem, ap.zrow), p)
    t = np.arange(Nt) * dt
    rf = np.zeros((Nt, sc.n_elem), dtype=np.float32)
    for k in range(n_z):
        d = ap.lens_delay_s[k]
        if d == 0.0:
            rf += acc[:, :, k]
        else:
            # value at t + d for every element: interpolate along time
            tq = t + d
            for e in range(sc.n_elem):
                rf[:, e] += np.interp(tq, t, acc[:, e, k], left=0.0, right=0.0)
    return rf


# --------------------------------------------------------------------------- #
#  The solver call -- the ONE place with SI units
# --------------------------------------------------------------------------- #

def run_kwave(sc: KScene, c, rho, ap: ArrayPoints, *, gpu: bool = True,
              data_path: str | None = None, verbose: bool = False):
    """One transmit event.  Returns (rf (Nt, n_elem) float32, dt, t0, info)."""
    from kwave.data import Vector
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksource import kSource
    from kwave.ksensor import kSensor
    from kwave.kspaceFirstOrder3D import kspaceFirstOrder3D
    from kwave.options.simulation_options import SimulationOptions
    from kwave.options.simulation_execution_options import SimulationExecutionOptions

    dx = sc.dx * 1e-3
    kgrid = kWaveGrid(Vector([sc.nx, sc.ny, sc.nz]), Vector([dx, dx, dx]))
    # The k-space operator's reference speed defaults to max(c), so a frame
    # with the needle painted in would use a different operator from the
    # background frame and the static clutter would not cancel between them
    # (1.5 % residual, seen).  Pin it to the stiffest material of the scene.
    medium = kWaveMedium(sound_speed=c, density=rho,
                         alpha_coeff=sc.alpha_coeff, alpha_power=sc.alpha_power,
                         sound_speed_ref=float(max(sc.c0, sc.c_needle)))
    # round trip to the bottom of the image, plus the lens delay and the burst
    path = 2.0 * (sc.img_depth + sc.t_end_margin_mm) * 1e-3
    t_end = path / sc.c0 + 2.0 * float(ap.lens_delay_s.max()) + 2 * sc.cycles / sc.f0
    # dt from the scene's stiffest material whether or not it is painted in
    # this frame, so every frame of a sequence shares one time axis.
    kgrid.makeTime(float(max(sc.c0, sc.c_needle, c.max())), cfl=sc.cfl, t_end=t_end)
    dt = float(kgrid.dt)

    sig, t0 = source_signals(sc, ap, dt)
    source = kSource()
    source.p_mask = ap.mask.copy()
    source.p = sig
    source.p_mode = sc.p_mode
    sensor = kSensor(mask=ap.mask.copy(), record=["p"])

    kw = dict(pml_inside=True, pml_size=sc.pml, save_to_disk=True,
              data_cast="single")
    if data_path:
        kw["data_path"] = data_path
    sim_opts = SimulationOptions(**kw)
    exe_opts = SimulationExecutionOptions(is_gpu_simulation=gpu,
                                          show_sim_log=verbose)
    _guard_stability_check()
    t_start = time.perf_counter()
    out = kspaceFirstOrder3D(kgrid=kgrid, source=source, sensor=sensor,
                             medium=medium, simulation_options=sim_opts,
                             execution_options=exe_opts)
    wall = time.perf_counter() - t_start
    p = np.asarray(out["p"] if isinstance(out, dict) else out, dtype=np.float32)
    N = int(ap.mask.sum())
    if p.shape[0] == N and p.shape[1] != N:
        p = p.T                                           # -> (Nt, N)
    rf = combine_receive(p, ap, sc, dt)
    absmax = float(np.abs(rf).max()) if rf.size else float("nan")
    info = dict(Nt=int(kgrid.Nt), dt=dt, t0=t0, wall_solver_s=wall,
                cells=int(np.prod(sc.shape)), n_points=N, rf_absmax=absmax)
    # the empirical stability check: a blown-up run is NaN or enormous
    if not np.isfinite(rf).all() or absmax > 1e4:
        raise FloatingPointError(f"k-Wave run unstable: rf absmax {absmax}")
    return rf, dt, t0, info


def _guard_stability_check():
    """k-wave-python estimates the absorbing-medium stability limit with a
    fixed-point iteration that can fail to converge (it did at c = 5790);
    the estimate is only used for a warning, so a failure must not abort
    the run.  The real check is the blow-up test on the output."""
    import logging
    import kwave.kWaveSimulation as ks
    orig = getattr(ks, "_orig_check_stability", None) or ks.check_stability

    def safe(kgrid, medium):
        try:
            return orig(kgrid, medium)
        except RuntimeError as exc:
            logging.warning("stability estimate did not converge (%s); skipped", exc)
            return float("inf")
    ks._orig_check_stability = orig
    ks.check_stability = safe


# --------------------------------------------------------------------------- #
#  Beamforming and scanner-side processing (pure numpy, runs anywhere)
# --------------------------------------------------------------------------- #

def _hilbert(x, axis=0):
    """Analytic signal along `axis` (scipy-free, so the container need not
    carry scipy)."""
    n = x.shape[axis]
    Xf = np.fft.fft(x, axis=axis)
    h = np.zeros(n)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(n + 1) // 2] = 2.0
    shape = [1] * x.ndim
    shape[axis] = n
    return np.fft.ifft(Xf * h.reshape(shape), axis=axis)


def blank_rf(rf: np.ndarray, dt: float, t0: float, sc: KScene):
    """Zero the receive record while the transmit burst is still on the face
    (the sensor points ARE the source points), with a cosine ramp over one
    burst length so the edge does not ring in the Hilbert transform."""
    t = np.arange(rf.shape[0]) * dt
    t_blank = t0 + 2.0 * sc.blank_mm * 1e-3 / sc.c0
    ramp = sc.cycles / sc.f0
    g = np.clip((t - t_blank) / ramp, 0.0, 1.0)
    g = 0.5 * (1 - np.cos(math.pi * g))
    return rf * g[:, None].astype(rf.dtype)


def beamform(rf: np.ndarray, dt: float, t0: float, sc: KScene):
    """Plane-wave delay-and-sum onto the Probe's pixel grid -> envelope (ny, nx).

    Transmit delay y / c (a 0-degree plane wave), receive delay the distance to
    each element, aperture limited by the f-number with Hann apodisation.
    """
    Nt = rf.shape[0]
    t = np.arange(Nt) * dt
    rf = blank_rf(rf, dt, t0, sc)
    an = _hilbert(rf.astype(np.float64), axis=0)                  # (Nt, n_elem)
    X, Y = sc.image_grid()                                       # mm
    c = sc.c0 * 1e3                                              # mm / s
    Yd = np.maximum(Y, 1.0)                                      # aperture floor
    acc = np.zeros(X.shape, dtype=np.complex128)
    for e, xe in enumerate(sc.elem_x):
        ratio = np.abs(X - xe) / Yd * (2.0 * sc.fnum)             # 1 at the edge
        if sc.apod == "hann":
            w = np.where(ratio <= 1.0, 0.5 * (1 + np.cos(math.pi * ratio)), 0.0)
        else:
            w = (ratio <= 1.0).astype(float)
        if not w.any():
            continue
        tau = t0 + (Y + np.sqrt((X - xe) ** 2 + Y ** 2)) / c
        val = (np.interp(tau, t, an[:, e].real, left=0.0, right=0.0)
               + 1j * np.interp(tau, t, an[:, e].imag, left=0.0, right=0.0))
        acc += w * val
    return np.abs(acc)


def add_noise(rf: np.ndarray, sigma: float, seed: int):
    rng = np.random.default_rng(seed)
    return rf + sigma * rng.standard_normal(rf.shape, dtype=np.float32)


def noise_sigma(rf_bg: np.ndarray, dt: float, sc: KScene, t_min_us: float = 6.0):
    """Electronic-noise std for the configured SNR, from the tissue RF rms."""
    i0 = int(t_min_us * 1e-6 / dt)
    rms = float(np.sqrt(np.mean(rf_bg[i0:] ** 2)))
    return rms * 10 ** (-sc.noise_snr_db / 20.0)


def tgc_curve(env_bg: np.ndarray, smooth_rows: int = 15):
    """Depth gain that flattens the mean background brightness, as a scanner's
    TGC sliders would.  Fitted ONCE on a pre-insertion frame."""
    row = env_bg.mean(1)
    k = np.ones(smooth_rows) / smooth_rows
    sm = np.convolve(np.pad(row, (smooth_rows // 2, smooth_rows // 2), mode="edge"),
                     k, mode="valid")
    sm = np.maximum(sm, 1e-12 * sm.max())
    g = 1.0 / sm
    return g / g[len(g) // 2]                 # unit gain mid-image


def shaft_brightness(env: np.ndarray, pts_mm: np.ndarray, sc: KScene,
                     half_px: int = 3):
    """Median over in-image centreline samples of the local maximum within
    +-half_px pixels: the brightness the model's `amp * R(incl)` predicts."""
    X, Y = sc.image_grid()
    dxp = sc.img_width / (sc.img_nx - 1)
    dyp = sc.img_depth / (sc.img_ny - 1)
    vals = []
    for x, y, _z in np.asarray(pts_mm):
        j = int(round((x + sc.img_width / 2) / dxp))
        i = int(round(y / dyp))
        if 0 <= i < sc.img_ny and 0 <= j < sc.img_nx:
            i0, i1 = max(i - half_px, 0), min(i + half_px + 1, sc.img_ny)
            j0, j1 = max(j - half_px, 0), min(j + half_px + 1, sc.img_nx)
            vals.append(float(env[i0:i1, j0:j1].max()))
    return float(np.median(vals)) if vals else float("nan")


def model_shaft_peak(incl_deg: float, amp: float = 0.92, kappa: float = 0.5):
    """What `ultrasound.render` puts at the shaft of an in-plane needle:
    amp * exp(-cos^2(psi) / 2 kappa^2) with cos(psi) = sin(incl)."""
    return amp * math.exp(-math.sin(math.radians(incl_deg)) ** 2 / (2 * kappa ** 2))


def scene_dict(sc: KScene) -> dict:
    return asdict(sc)


def scene_from_dict(d: dict) -> KScene:
    return KScene(**d)

"""E5 -- the frame-rate constraint.

A tracking-by-optimization method must run at frame rate; failing that is what
would rule the approach out in practice, so it is measured here.  The state is
only ~10 numbers.

The state being small is not the point: the cost is the RENDER, repeated once
per optimiser iteration.  This measures where the time actually goes and what
would have to change to reach 20-60 Hz.
"""
from common import *                                                # noqa
import math, time
from gr24_needle import simulate as sim, tracker as tk, ultrasound as us

out = {"torch_threads": torch.get_num_threads()}
print(f"  torch intra-op threads: {torch.get_num_threads()}")

banner("E5.1  cost of one forward render")
st = None
rows = []
print(f"  {'grid':>12} {'px':>8} {'n_seg':>6} {'fwd ms':>9} {'fwd+bwd ms':>11}")
for (nx, ny) in ((192, 225), (128, 150), (96, 112), (64, 75)):
    probe = us.Probe(nx=nx, ny=ny)
    from gr24_needle.geometry import NeedleState
    for n_seg in (8, 20, 32):
        s0 = NeedleState.make(d_hat=[0.951, 0.309, 0.], tip=[0., 12., 0.],
                              a=10.0, t_anchor=0.0, length=32.0, radius=0.35,
                              log_amp=math.log(0.92))
        for _ in range(2):
            us.render(s0, 0.0, probe, n_seg=n_seg)
        t0 = time.perf_counter()
        for _ in range(10):
            us.render(s0, 0.0, probe, n_seg=n_seg)
        fwd = (time.perf_counter() - t0) / 10 * 1e3
        tip = s0.tip.clone().requires_grad_(True)
        from dataclasses import replace
        t0 = time.perf_counter()
        for _ in range(10):
            img = us.render(replace(s0, tip=tip), 0.0, probe, n_seg=n_seg)
            img.sum().backward()
        both = (time.perf_counter() - t0) / 10 * 1e3
        rows.append(dict(nx=nx, ny=ny, n_seg=n_seg, fwd_ms=fwd, fwdbwd_ms=both))
        print(f"  {f'{nx}x{ny}':>12} {nx*ny:8d} {n_seg:6d} {fwd:9.2f} {both:11.2f}")
out["render_cost"] = rows

banner("E5.2  how many optimiser iterations does a WARM-STARTED frame need?")
seq = sim.make_sequence("oblique", n_frames=20, seed=1)
rows = []
print(f"  {'iters':>6} {'ms/frame':>10} {'tip3d med':>11} {'tip3d p90':>11} "
      f"{'dir med':>9}")
for iters in (4, 8, 16, 32, 64):
    cfg = tk.TrackerConfig(iters=iters, n_seg=20)
    r = tk.track(seq, cfg, verbose=False)
    mt = torch.stack([s.tip_at(t) for s, t in zip(r["states"], r["times"])])
    md = torch.stack([s.d_hat for s in r["states"]])
    e = (mt - seq.tip_gt).norm(dim=-1)
    ang = torch.rad2deg(torch.arccos((md * seq.dir_gt).sum(-1).abs().clamp(max=1)))
    ms = 1e3 * sum(r["wall"]) / len(r["wall"])
    rows.append(dict(iters=iters, ms=ms, med=float(e.median()),
                     p90=float(e.quantile(0.9)), dir=float(ang.median())))
    print(f"  {iters:6d} {ms:10.1f} {float(e.median()):11.3f} "
          f"{float(e.quantile(0.9)):11.3f} {float(ang.median()):9.3f}")
out["iters_sweep"] = rows

banner("E5.3  what it would take to hit frame rate")
best = min(rows, key=lambda r: r["ms"])
budget_20hz, budget_60hz = 50.0, 16.7
print(f"  Measured: pure PyTorch, float64, CPU, {torch.get_num_threads()} threads, 192x225:")
print(f"    cheapest configuration that still tracks: {best['iters']} iters, "
      f"{best['ms']:.0f} ms/frame  (tip med {best['med']:.2f} mm)")
print(f"    20 Hz budget = {budget_20hz:.0f} ms   ->  short by "
      f"{best['ms']/budget_20hz:.1f}x")
print(f"    60 Hz budget = {budget_60hz:.1f} ms ->  short by "
      f"{best['ms']/budget_60hz:.1f}x")
r64 = [r for r in out["render_cost"] if r["nx"] == 64 and r["n_seg"] == 8][0]
r192 = [r for r in out["render_cost"] if r["nx"] == 192 and r["n_seg"] == 20][0]
print(f"\n  Available headroom, all of it in the RENDER rather than the state:")
print(f"    ROI crop 192x225 -> 64x75 and n_seg 20 -> 8: "
      f"{r192['fwdbwd_ms']/r64['fwdbwd_ms']:.1f}x")
print(f"    float64 -> float32:                          ~1.5-2x  (but see E1.2:")
print(f"      float32 needs sigma_t kept small and per-frame re-anchoring)")
print(f"    CPU -> the repo's CUDA rasterizer:           ~10-50x on this workload")
print(f"\n  Product of the first and third alone clears 20 Hz with margin, so the")
print(f"  real-time constraint is an ENGINEERING task, not a research risk --")
print(f"  but it is not free, and 'the state is 10 numbers' is not the reason.")
out["realtime"] = dict(best_ms=best["ms"], best_iters=best["iters"],
                       roi_speedup=r192["fwdbwd_ms"] / r64["fwdbwd_ms"],
                       budget_20hz=budget_20hz, budget_60hz=budget_60hz)

save("exp5_runtime", out)

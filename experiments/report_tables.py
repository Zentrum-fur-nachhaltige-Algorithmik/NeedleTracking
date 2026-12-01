"""Emit the results tables for README.md from results/*.json.

Deliberately does not import `common` (and so not torch): it only reads JSON.
"""
import json
import pathlib

R = pathlib.Path(__file__).resolve().parent.parent / "results"
def load(n):
    p = R / f"{n}.json"
    return json.loads(p.read_text()) if p.exists() else None

lines = []
w = lines.append

e3 = load("exp3_tracking")
if e3:
    regs = [k for k in e3 if k not in ("config", "ablations")]
    w("### Tracking (exp3)\n")
    w("Median / p90 3-D tip error in mm, over 50 frames at 20 fps. Both methods "
      "use the same 2-D front end; errors are scored modulo the reflection of "
      "F8. \"tip out of plane\" restricts to frames where the tip itself is "
      "outside the elevational slab.\n")
    w("| regime | frames w/ tip out of plane | 2-D detector, all | Gr(2,4), all | "
      "2-D detector, tip out | Gr(2,4), tip out | dir err (deg) base / model |")
    w("| --- | --- | --- | --- | --- | --- | --- |")
    def fmt(d):
        return "n/a" if d is None else f"{d['median']:.2f} / {d['p90']:.2f}"
    for r in regs:
        d = e3[r]
        w(f"| `{r}` | {d['n_invisible_tip']} | "
          f"{fmt(d['baseline_all']['tip3d_mm'])} | {fmt(d['model_all']['tip3d_mm'])} | "
          f"{fmt(d['baseline_tip_invisible']['tip3d_mm'])} | "
          f"{fmt(d['model_tip_invisible']['tip3d_mm'])} | "
          f"{d['baseline_all']['dir_deg']['median']:.2f} / "
          f"{d['model_all']['dir_deg']['median']:.2f} |")
    w("")
    if "ablations" in e3:
        w("### Ablations, on `oblique` (exp3)\n")
        w("| configuration | tip3d median (mm) | p90 | direction median (deg) |")
        w("| --- | --- | --- | --- |")
        for k, v in e3["ablations"].items():
            w(f"| {k} | {v['tip3d_mm']['median']:.2f} | "
              f"{v['tip3d_mm']['p90']:.2f} | {v['dir_deg']['median']:.2f} |")
        w("")

e12 = load("exp12_fanout")
e12g = load("exp12_gated")
if e12:
    S = dict(e12["summary"])
    if e12g:
        S.update(e12g["summary"])
    regs = e12["config"]["regimes"]
    meths = list(e12["config"]["methods"]) + (e12g["config"]["methods"] if e12g else [])
    n_runs = len(e12["rows"]) + (len(e12g["rows"]) if e12g else 0)
    w("### Over 10 seeds (exp12)\n")
    w(f"The same comparison as above with the single-seed limitation removed: "
      f"{len(regs)} regimes x {e12['config']['seeds']} clutter seeds x {len(meths)} "
      f"methods = {n_runs} independent tracks, run on CPU workers ("
      f"{e12['config'].get('backend', '?')}; {len(e12['rows'])} of them in "
      f"{e12['wall_s']:.0f} s). `direct` is `geometry` with the Gr(2,4) round trip "
      f"replaced by F1's closed form; `fused` adds the detector endpoint as an axial "
      f"observation; `gated` weights that observation by the model's predicted tip "
      f"visibility.\n")
    w("Median across seeds of the per-run median tip error, with the inter-quartile "
      "spread across seeds and the worst seed:\n")
    w("| regime | method | tip med | IQR | worst seed | out-of-plane med |")
    w("| --- | --- | --- | --- | --- | --- |")
    for r in regs:
        for i, m in enumerate(meths):
            d = S.get(f"{r}/{m}")
            if d is None:
                continue
            t = d["tip_med"]
            oop = d.get("oop_med")
            oop_s = f"{oop['median']:.2f}" if oop else "—"
            w(f"| {'`' + r + '`' if i == 0 else ''} | {m} | {t['median']:.2f} | "
              f"{t['iqr']:.2f} | {t['hi']:.2f} | {oop_s} |")
    w("")

e5 = load("exp5_runtime")
if e5:
    w("### Runtime (exp5)\n")
    w(f"Pure PyTorch, float64, CPU, {e5.get('torch_threads', '?')} threads, "
      "192x225 image.\n")
    w("| optimiser iters / frame | ms / frame | tip3d median (mm) | p90 |")
    w("| --- | --- | --- | --- |")
    for r in e5["iters_sweep"]:
        w(f"| {r['iters']} | {r['ms']:.0f} | {r['med']:.2f} | {r['p90']:.2f} |")
    rt = e5["realtime"]
    w("")
    w(f"Cheapest configuration that still tracks: **{rt['best_iters']} iterations, "
      f"{rt['best_ms']:.0f} ms/frame** — {rt['best_ms']/rt['budget_20hz']:.1f}x "
      f"short of a 20 Hz budget and "
      f"{rt['best_ms']/rt['budget_60hz']:.1f}x short of 60 Hz.\n")
    # `rt['roi_speedup']` (12.3x) is superseded: it bundled the crop with
    # n_seg 20 -> 8 and was measured on a bare render, not in the tracker.
    # The README's ROI block has the end-to-end numbers.

e6 = load("exp6_observability")
if e6:
    w("### Single-frame observability (exp6.1)\n")
    w("| frame | t (s) | null directions | condition number | softest direction |")
    w("| --- | --- | --- | --- | --- |")
    for r in e6["information"]:
        soft = ", ".join(f"`{k}`={v:.2f}" for k, v in r["softest"][:3])
        w(f"| {r['frame']} | {r['t']:.2f} | {r['n_null']} of 11 | "
          f"{r['cond']:.2e} | {soft} |")
    w("")
    w("### Laplace covariance calibration (exp6.2)\n")
    w("| coord | RMS error (mm) | reported sd (mm) | over-confidence |")
    w("| --- | --- | --- | --- |")
    for k, v in e6["calibration"].items():
        w(f"| `{k}` | {v['rms_mm']:.3f} | {v['mean_sd_mm']:.4f} | "
          f"{v['factor']:.0f}x |")
    w("")

e11 = load("exp11_error_modes")
if e11:
    w("### Error decomposed in the shaft frame (exp11)\n")
    w("| regime | seed | axial med (mm) | transverse med | elevational med | "
      "worst frame | % axial at worst |")
    w("| --- | --- | --- | --- | --- | --- | --- |")
    for r in e11["rows"]:
        w(f"| `{r['regime']}` | {r['seed']} | {r['axial_med']:.2f} | "
          f"{r['trans_med']:.2f} | {r['elev_med']:.2f} | "
          f"{r['peak_err']:.2f} mm at {r['peak_t']:.2f} s | "
          f"{100*r['peak_axial_frac']:.0f}% |")
    w("")

e10 = load("exp10_amp_ablation")
if e10:
    w("### Amplitude ablation at azimuth 0, where the degeneracy is live (exp10)\n")
    w("| regime | amplitude | tip3d med (mm) | p90 | dir med (deg) | amp est |")
    w("| --- | --- | --- | --- | --- | --- |")
    for r in e10["rows"]:
        w(f"| `{r['regime']}` | {r['amplitude']} | {r['med']:.2f} | "
          f"{r['p90']:.2f} | {r['dir']:.2f} | {r['amp']:.2f} |")
    w("")

e9 = load("exp9_tip_lever")
if e9:
    w("### Tip-extrapolation lever (exp9.1)\n")
    w("| azimuth | 1/sin(eps) | tip err from 0.1 mm in z | tip err from 0.5 deg |")
    w("| --- | --- | --- | --- |")
    for r in e9["lever"]:
        w(f"| {r['eps_deg']:.1f} deg | {r['lever']:.1f}x | {r['err_z']:.2f} mm | "
          f"{r['err_eps']:.2f} mm |")
    w("")

e7 = load("exp7_outofplane")
if e7:
    w("### Out-of-plane identifiability (exp7.3)\n")
    w("| azimuth | true \\|z\\| (mm) | \\|z\\| est, amplitude free | amplitude est | "
      "\\|z\\| est, amplitude calibrated |")
    w("| --- | --- | --- | --- | --- |")
    for r in e7["identifiability"]["rows"]:
        w(f"| {r['azim']:.1f} deg | {r['z_true']:.2f} | {r['z_free']:.2f} | "
          f"{r['amp_free']:.2f} | {r['z_cal']:.2f} |")
    i = e7["identifiability"]
    w("")
    w(f"Mean \\|z\\| error: free amplitude **{i['err_free_parallel_mm']:.2f} mm** "
      f"with the shaft parallel to the plane vs "
      f"**{i['err_free_oblique_mm']:.2f} mm** oblique; calibrated amplitude "
      f"**{i['err_cal_mm']:.2f} mm** throughout.\n")

e13 = load("exp13_clinical_sweep")
if e13 and "marginal" in e13.get("summary", {}):
    su, cf = e13["summary"], e13["config"]
    ms = su["methods"]
    LBL = {"incl": "inclination (deg)", "azim": "azimuth (deg)",
           "radius": "shaft radius (mm)", "sigma_elev": "beam half-width (mm)",
           "depth_mm": "imaging depth (mm)"}
    w("### The clinical sweep (exp13)\n")
    w(f"{su['n_rows']} independent tracks ({su['n_errors']} failures) on the "
      f"`{cf.get('regime', '?')}` regime, a grid over "
      + " x ".join(LBL.get(a, a) for a in su["axes"])
      + f" x {cf['seeds']} clutter seeds x {len(ms)} methods. Median across "
      "seeds of the per-run median 3-D tip error, in mm.\n")
    for a in su["axes"]:
        vals = list(su["marginal"][a])
        w(f"**By {LBL.get(a, a)}** (marginal: median over every other axis)\n")
        w("| method | " + " | ".join(vals) + " |")
        w("| --- |" + " --- |" * len(vals))
        for m in ms:
            cells = []
            for v in vals:
                g = su["marginal"][a][v][m]["tip_med"]
                cells.append("n/a" if g is None else f"{g['median']:.2f}")
            w(f"| `{m}` | " + " | ".join(cells) + " |")
        w("")
    h = su["head_to_head_summary"]
    w(f"`geometry` beats `detector` in **{h['n_model_better']} of "
      f"{h['n_cells']}** cells of the full crossing; the largest win is "
      f"{h['best_ratio']:.1f}x and the largest loss {1/h['worst_ratio']:.1f}x.\n")
    tol = {m: su["envelope"]["azim"][m] for m in ms} if "azim" in su["envelope"] else {}
    if tol:
        w("Usable azimuth envelope — the largest azimuth whose median tip error "
          "is still under each tolerance:\n")
        w("| method | < 1 mm | < 2 mm | < 5 mm |")
        w("| --- | --- | --- | --- |")
        for m in ms:
            t = tol[m]
            w(f"| `{m}` | " + " | ".join(
                (t[k] + " deg") if t[k] is not None else "—"
                for k in ("under_1mm", "under_2mm", "under_5mm")) + " |")
        w("")

e4 = load("exp4_chain_horizon")
if e4:
    v = e4["verdict"]
    w("### Extrapolation horizons (exp4.4)\n")
    w(f"R = 320 mm, 0.25 mm annotation noise, 1 s fit window, K = 3:\n")
    w(f"| | 1 mm tolerance | 2 mm tolerance |")
    w(f"| --- | --- | --- |")
    w(f"| shaft horizon | {v['horizon_1mm']:.2f} s | {v['horizon_2mm']:.2f} s |")
    w(f"| **tip** horizon | {v.get('tip_horizon_1mm', float('nan')):.2f} s | "
      f"{v.get('tip_horizon_2mm', float('nan')):.2f} s |")
    w(f"| measured dropout | {v['typical_dropout_s']:.2f} s | |")
    w("")
    hn = e4.get("horizon_vs_noise", {}).get("n=0.25_W=1.0")
    if hn:
        w("The verdict row is a single annotation-noise draw (seed 0). The 8-seed "
          "median for the same setting (exp4.3):\n")
        w("| | 1 mm tolerance | 2 mm tolerance |")
        w("| --- | --- | --- |")
        w(f"| shaft horizon | {hn['shaft']['1.0']:.2f} s | {hn['shaft']['2.0']:.2f} s |")
        w(f"| **tip** horizon | {hn['tip']['1.0']:.2f} s | {hn['tip']['2.0']:.2f} s |")
        w("")

txt = "\n".join(lines)
(R / "tables.md").write_text(txt)
print(txt)

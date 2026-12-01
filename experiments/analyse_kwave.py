"""Step 4 analysis: what survives when the frames come from k-Wave.

Reads what `modal_wavesim.py --sequence ...` wrote --

    results/exp15_kwave/<regime>_s<seed>.npz    k-Wave + synthetic frames, GT
    results/exp15_kwave_tracks.json             tracking rows on both sources

-- and produces

    results/exp15_kwave_summary.json   per regime/method: tip error on k-Wave
                                       frames vs on the model's own frames,
                                       and the visibility check (F3)
    results/fig5_kwave_frames.png      k-Wave vs synthetic frame, per regime
    results/fig6_kwave_visibility.png  shaft brightness vs the model's vis_gt

numpy + matplotlib only; runs in any interpreter.

    python experiments/analyse_kwave.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent.resolve()
RESULTS = HERE.parent / "results"
sys.path.insert(0, str(HERE))
import wavesim as w  # noqa: E402

METRICS = ("tip_med", "tip_p90", "axial_med", "trans_med", "elev_med", "oop_med")


def load_sequences():
    seqs = {}
    for f in sorted((RESULTS / "exp15_kwave").glob("*_s*.npz")):
        stem = f.stem
        rg, s = stem.rsplit("_s", 1)
        z = np.load(f)
        seqs[(rg, int(s))] = {k: z[k] for k in z.files}
        seqs[(rg, int(s))]["meta"] = json.loads(str(z["meta"]))
        seqs[(rg, int(s))]["scene"] = w.scene_from_dict(json.loads(str(z["scene"])))
    return seqs


def visibility_check(seqs):
    """F3 on independent physics: does the rendered shaft brightness track the
    model's visibility (elevational Gaussian x specular cosine)?"""
    out = {}
    for (rg, s), d in seqs.items():
        sc = d["scene"]
        meta = d["meta"]
        peak0 = w.model_shaft_peak(float(meta["incl_deg"]), float(meta["amp"]))
        kw = np.array([w.shaft_brightness(d["frames"][i], d["centrelines"][i], sc)
                       for i in range(len(d["frames"]))])
        syn = np.array([w.shaft_brightness(d["synthetic"][i], d["centrelines"][i], sc)
                        for i in range(len(d["frames"]))])
        vis = np.asarray(d["vis_gt"], float)
        ok = np.isfinite(kw) & np.isfinite(syn)
        corr = (float(np.corrcoef(kw[ok], vis[ok])[0, 1])
                if ok.sum() > 2 and vis[ok].std() > 1e-6 else None)
        corr_syn = (float(np.corrcoef(syn[ok], vis[ok])[0, 1])
                    if ok.sum() > 2 and vis[ok].std() > 1e-6 else None)
        out[f"{rg}/s{s}"] = dict(
            model_peak=peak0,
            kwave_brightness=kw.tolist(), synthetic_brightness=syn.tolist(),
            vis_gt=vis.tolist(),
            corr_kwave_vs_vis=corr, corr_synthetic_vs_vis=corr_syn,
            kwave_over_synthetic_median=float(np.nanmedian(kw[ok] / np.maximum(syn[ok], 1e-6)))
            if ok.any() else None)
    return out


def tracking_table(payload):
    """tip error medians, k-Wave frames vs the model's own frames, and the
    ratio: > 1 means the independent physics is harder."""
    rows = [r for r in payload.get("rows", []) if "error" not in r]
    errs = [r for r in payload.get("rows", []) if "error" in r]
    table = {}
    for rg in sorted({r["regime"] for r in rows}):
        for m in sorted({r["method"] for r in rows}):
            cell = {}
            for tag in ("kwave", "synthetic"):
                g = [r for r in rows if r["regime"] == rg and r["method"] == m
                     and r["tag"] == tag]
                if not g:
                    continue
                cell[tag] = {k: float(np.nanmedian([float(r[k]) for r in g
                                                    if r.get(k) is not None]))
                             for k in METRICS if any(r.get(k) is not None for r in g)}
                cell[tag]["n_seeds"] = len(g)
            if "kwave" in cell and "synthetic" in cell:
                cell["ratio_tip_med"] = (cell["kwave"]["tip_med"]
                                         / max(cell["synthetic"]["tip_med"], 1e-9))
            table[f"{rg}/{m}"] = cell
    return table, [dict(regime=e["regime"], method=e["method"], tag=e.get("tag"),
                        error=e["error"]) for e in errs]


# Figures are drawn at the width of a printed page (6.5 in) with 8-9 pt type,
# in the regime order of the paper, with colours that remain distinguishable
# under colour-vision deficiency (Okabe-Ito) and a second cue (line style or
# marker) for every curve.
REGIME_ORDER = ["in_plane", "oblique", "exit_cv", "dropout", "steep", "bevel"]
BLACK, VERMILLION, BLUE, YELLOW = "#000000", "#D55E00", "#0072B2", "#F0E442"


def _rc():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "font.family": "DejaVu Sans"})
    return plt


def _ordered(keys, regime_of):
    return sorted(keys, key=lambda k: (REGIME_ORDER.index(regime_of(k))
                                       if regime_of(k) in REGIME_ORDER else 99))


def fig_frames(seqs, dest):
    plt = _rc()
    keys = _ordered(seqs, lambda k: k[0])
    if not keys:
        return
    ncol = 3
    nblk = math.ceil(len(keys) / ncol)
    fig, ax = plt.subplots(2 * nblk, ncol, figsize=(6.5, 2.75 * nblk), squeeze=False)
    for a in ax.ravel():
        a.set_axis_off()
    for n, key in enumerate(keys):
        d = seqs[key]
        sc = d["scene"]
        i = len(d["frames"]) // 2
        ext = [-sc.img_width / 2, sc.img_width / 2, sc.img_depth, 0]
        blk, col = divmod(n, ncol)
        for row, (name, fr) in enumerate((("k-Wave", d["frames"]),
                                          ("forward model", d["synthetic"]))):
            a = ax[2 * blk + row, col]
            a.set_axis_on()
            a.imshow(np.clip(fr[i], 0, 1.5), cmap="gray", extent=ext, aspect="equal",
                     vmin=0, vmax=1.5)
            a.plot(*d["tip_gt"][i][:2], marker="o", ms=9, mfc="none", mec=YELLOW,
                   mew=1.2, ls="none")
            a.set_xticks([]); a.set_yticks([])
            if row == 0:
                a.set_title(key[0], fontfamily="monospace")
            if col == 0:
                a.set_ylabel(name)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    fig.savefig(dest, dpi=300)
    plt.close(fig)


def fig_visibility(vis, dest):
    plt = _rc()
    keys = _ordered(vis, lambda k: k.split("/")[0])
    if not keys:
        return
    ncol = 3
    nrow = math.ceil(len(keys) / ncol)
    fig, ax = plt.subplots(nrow, ncol, figsize=(6.5, 2.05 * nrow + 0.45),
                           squeeze=False, sharex=True, sharey=True)
    for a in ax.ravel()[len(keys):]:
        a.set_axis_off()
    top = 2.4
    for n, key in enumerate(keys):
        v = vis[key]
        a = ax[divmod(n, ncol)]
        t = np.arange(len(v["vis_gt"]))
        kw = np.array(v["kwave_brightness"]) / v["model_peak"]
        syn = np.array(v["synthetic_brightness"]) / v["model_peak"]
        a.plot(t, syn, color=BLUE, ls="--", lw=1.1,
               label="forward-model shaft brightness")
        a.plot(t, kw, color=VERMILLION, ls="-", lw=1.1, marker="o", ms=2.2,
               label="k-Wave shaft brightness")
        a.plot(t, v["vis_gt"], color=BLACK, ls="-", lw=1.8, label="visibility of the model")
        c = v["corr_kwave_vs_vis"]
        a.set_title(key.split("/")[0], fontfamily="monospace", loc="left")
        if c is not None:
            a.set_title(f"r = {c:.2f}", loc="right")
        a.set_ylim(0, top)
        a.grid(True, lw=0.3, color="0.85")
        if n // ncol == nrow - 1:
            a.set_xlabel("frame")
        if n % ncol == 0:
            a.set_ylabel("relative brightness")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(dest, dpi=300)
    plt.close(fig)


def main():
    seqs = load_sequences()
    print(f"{len(seqs)} sequences")
    vis = visibility_check(seqs)
    for k, v in vis.items():
        print(f"  {k:14s} corr(kWave shaft, vis_gt) = {v['corr_kwave_vs_vis']}"
              f"   corr(synthetic, vis_gt) = {v['corr_synthetic_vs_vis']}"
              f"   kWave/synthetic brightness = {v['kwave_over_synthetic_median']}")
    summary = dict(visibility=vis)
    tracks_file = RESULTS / "exp15_kwave_tracks.json"
    if tracks_file.exists():
        payload = json.loads(tracks_file.read_text())
        table, errs = tracking_table(payload)
        summary.update(tracking=table, errors=errs, render=payload.get("render"),
                       config=payload.get("config"))
        print("\n%-22s %10s %10s %7s" % ("regime/method", "kWave", "synthetic", "ratio"))
        for k, c in table.items():
            kw = c.get("kwave", {}).get("tip_med")
            sy = c.get("synthetic", {}).get("tip_med")
            r = c.get("ratio_tip_med")
            print("%-22s %10s %10s %7s" % (
                k, f"{kw:.2f}" if kw is not None else "-",
                f"{sy:.2f}" if sy is not None else "-",
                f"{r:.2f}" if r is not None else "-"))
        if errs:
            print(f"\n{len(errs)} failed tracks:")
            for e in errs:
                print("  ", e)
    (RESULTS / "exp15_kwave_summary.json").write_text(
        json.dumps(summary, indent=1, default=float))
    # The figures show the first seed only; the summary covers all of them.
    first = min(s for _, s in seqs) if seqs else None
    fig_frames({k: d for k, d in seqs.items() if k[1] == first},
               RESULTS / "fig5_kwave_frames.png")
    fig_visibility({k: v for k, v in vis.items() if k.endswith(f"/s{first}")},
                   RESULTS / "fig6_kwave_visibility.png")
    print(f"\n-> {RESULTS / 'exp15_kwave_summary.json'}, fig5_kwave_frames.png, "
          f"fig6_kwave_visibility.png")


if __name__ == "__main__":
    main()

"""Along-shaft brightness against depth: standard lens focus vs moved focus.

Isolates the depth dependence of the k-Wave shaft brightness (paper, section
"What it disagrees with").  The second sequence is rendered by
    modal run --detach modal_wavesim.py --sequence steep --seeds 1 --frames 50 --elev-focus 9
Each profile is computed twice: on the frames as imaged, and with the time-gain
compensation (the `tgc` array of the npz) divided out.

Run:  python focus_compare_kwave.py ../results/exp15_kwave/steep_s1.npz \
          ../results/exp15_kwave_focus9/steep_s1.npz ../results/exp15_focus_compare.json
"""
import json, sys
import numpy as np

def profile(npz, undo_tgc=False):
    d = np.load(npz)
    fr = d["frames"].astype(float)
    sc = json.loads(str(d["scene"]))
    W, D = sc["img_width"], sc["img_depth"]
    T, ny, nx = fr.shape
    if undo_tgc:
        fr = fr / d["tgc"][None, :, None]
    ys, bs, per_frame = [], [], []
    for i in range(T):
        v = []
        for p in d["centrelines"][i]:
            j = int(round((p[0] + W / 2) / W * (nx - 1))); r = int(round(p[1] / D * (ny - 1)))
            if 3 <= r < ny - 3 and 3 <= j < nx - 3:
                b = float(fr[i, r - 3:r + 4, j - 3:j + 4].max())
                ys.append(p[1]); bs.append(b); v.append(b)
        per_frame.append(float(np.median(v)) if v else float("nan"))
    ys, bs = np.array(ys), np.array(bs)
    bins = [(a, a + 4) for a in range(0, 24, 4)]
    med = [float(np.median(bs[(ys >= a) & (ys < b)])) if ((ys >= a) & (ys < b)).sum() > 5 else None for a, b in bins]
    slope, icpt = np.polyfit(ys, bs, 1)
    # within-frame slope, relative to that frame's mean, per 10 mm; median over frames
    rel = []
    for i in range(T):
        yy, bb = [], []
        for p in d["centrelines"][i]:
            j = int(round((p[0] + W / 2) / W * (nx - 1))); r = int(round(p[1] / D * (ny - 1)))
            if 3 <= r < ny - 3 and 3 <= j < nx - 3:
                yy.append(p[1]); bb.append(float(fr[i, r - 3:r + 4, j - 3:j + 4].max()))
        if len(yy) > 8 and max(yy) - min(yy) > 4:
            s, c = np.polyfit(yy, bb, 1); rel.append(10 * s / np.mean(bb))
    pf = np.array(per_frame)
    return dict(focus=sc["elev_focus"], bins_mm=bins, median_by_depth=med,
                pooled_slope_per10mm_rel=float(10 * slope / bs.mean()),
                within_frame_slope_per10mm_rel_median=float(np.median(rel)),
                seq_brightening=float(np.nanmedian(pf[-5:]) / np.nanmedian(pf[:5])),
                per_frame=per_frame, depth_max=float(ys.max()),
                clipped_frac=float((d["frames"] >= 0.999).mean()),
                gain=float(d["gain"]), tgc_at=[float(d["tgc"][int(y / D * (ny - 1))]) for y in (2, 6, 10, 14, 18, 22)])

out = {}
for name, f in zip(("focus18", "focus_moved"), sys.argv[1:3]):
    for undo in (False, True):
        r = profile(f, undo)
        out[f"{name}{'_noTGC' if undo else ''}"] = r
        print(name, "TGC removed" if undo else "as imaged", "| focus", r["focus"])
        print("   median by 4 mm depth bin:", [None if m is None else round(m, 3 if not undo else 5) for m in r["median_by_depth"]])
        print("   pooled slope %+.0f%%/10mm  within-frame %+.0f%%/10mm  sequence brightening %.2fx  clipped %.4f"
              % (100 * r["pooled_slope_per10mm_rel"], 100 * r["within_frame_slope_per10mm_rel_median"], r["seq_brightening"], r["clipped_frac"]))
    print("   gain", round(r["gain"], 4), "tgc at 2,6,..,22 mm", [round(x, 2) for x in r["tgc_at"]])
json.dump(out, open(sys.argv[3], "w"), indent=1)

"""Figures for the study."""
from common import *                                                # noqa
import json, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gr24_needle import simulate as sim

FIG = RESULTS

# ---- Fig 1: the five regimes ------------------------------------------------
regs = list(sim.REGIMES)
fig, axes = plt.subplots(len(regs), 5, figsize=(13, 2.6 * len(regs)))
for r, reg in enumerate(regs):
    seq = sim.make_sequence(reg, n_frames=50, seed=1)
    for c, i in enumerate((0, 12, 24, 36, 49)):
        ax = axes[r, c]
        ax.imshow(seq.frames[i], cmap="gray", vmin=0, vmax=1.4,
                  extent=[-seq.probe.width / 2, seq.probe.width / 2,
                          seq.probe.depth, 0])
        tp = seq.tip_gt[i]
        ax.plot(tp[0], tp[1], "r+", ms=11, mew=1.6)
        ax.set_title(f"{reg}  t={float(seq.times[i]):.2f}s  "
                     f"vis={float(seq.vis_gt[i]):.2f}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("Simulated B-mode regimes (red + = ground-truth tip)", y=1.0)
plt.tight_layout(); plt.savefig(FIG / "fig1_regimes.png", dpi=110)
plt.close()
print("fig1_regimes.png")

# ---- Fig 2: tracking error per frame ---------------------------------------
try:
    d = json.loads((RESULTS / "exp3_tracking.json").read_text())
except FileNotFoundError:
    d = None
if d:
    regs2 = [k for k in d if k in sim.REGIMES]
    fig, axes = plt.subplots(len(regs2), 1, figsize=(9, 2.4 * len(regs2)),
                             sharex=True)
    if len(regs2) == 1:
        axes = [axes]
    for ax, reg in zip(axes, regs2):
        pf = d[reg]["per_frame"]
        ax.plot(pf["t"], pf["baseline_tip_err"], color="tab:orange", lw=1.2,
                label="2-D detector (baseline)")
        ax.plot(pf["t"], pf["tip_err"], color="tab:blue", lw=1.6,
                label="Gr(2,4) MAP tracker")
        ax.fill_between(pf["t"], 0, 1, where=[v < 0.05 for v in pf["vis_gt"]],
                        transform=ax.get_xaxis_transform(), color="0.85",
                        zorder=0, label="shaft out of plane")
        ax.fill_between(pf["t"], 0, 1,
                        where=[v < 0.05 and w >= 0.05 for v, w in
                               zip(pf["tip_vis_gt"], pf["vis_gt"])],
                        transform=ax.get_xaxis_transform(), color="#ffe3b0",
                        zorder=0, label="tip out of plane")
        ax.set_ylabel("tip err (mm)"); ax.set_title(reg, fontsize=9)
        ax.set_yscale("log"); ax.grid(alpha=.3)
        if reg == regs2[0]:
            ax.legend(fontsize=7, ncol=2)
    axes[-1].set_xlabel("time (s)")
    plt.tight_layout(); plt.savefig(FIG / "fig2_tracking_error.png", dpi=120)
    plt.close(); print("fig2_tracking_error.png")

    # ---- Fig 3: predicted vs true visibility -------------------------------
    fig, axes = plt.subplots(1, len(regs2), figsize=(3.0 * len(regs2), 2.8),
                             sharey=True)
    for ax, reg in zip(np_axes := (axes if len(regs2) > 1 else [axes]), regs2):
        pf = d[reg]["per_frame"]
        ax.plot(pf["t"], pf["vis_gt"], "k-", lw=2, label="true in-plane mass")
        ax.plot(pf["t"], pf["vis_pred"], "--", color="tab:red", lw=1.5,
                label="model prediction")
        ax.set_title(reg, fontsize=9); ax.set_xlabel("t (s)"); ax.grid(alpha=.3)
    np_axes[0].set_ylabel("in-plane mass"); np_axes[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "fig3_visibility.png", dpi=120)
    plt.close(); print("fig3_visibility.png")

# ---- Fig 4: chain fit / horizon --------------------------------------------
try:
    e4 = json.loads((RESULTS / "exp4_chain_horizon.json").read_text())
except FileNotFoundError:
    e4 = None
if e4:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    Ks = e4["chain_residual"]["K"]
    for name, vals in e4["chain_residual"]["rms"].items():
        a1.loglog(Ks, [max(v, 1e-6) for v in vals], "o-",
                  label=f"R = {name} mm" if name != "straight" else "straight")
    a1.set_xlabel("K (chain segments)"); a1.set_ylabel("RMS residual (mm)")
    a1.set_title("Model error of a K-segment chain\n(2-plane TLS, 1 s window)")
    a1.axhline(0.5, color="k", ls=":", lw=1)
    a1.text(1.05, 0.55, "0.5 mm", fontsize=8)
    a1.grid(alpha=.3, which="both"); a1.legend(fontsize=7)

    def _get(d_, tol):
        return d_.get(str(tol), d_.get(tol))
    noise, s1, s2, t1, t2 = [], [], [], [], []
    for k, v in e4["horizon_vs_noise"].items():
        if "_W=1.0" in k:
            noise.append(float(k.split("_")[0][2:]))
            s1.append(_get(v["shaft"], 1.0)); s2.append(_get(v["shaft"], 2.0))
            t1.append(_get(v["tip"], 1.0));   t2.append(_get(v["tip"], 2.0))
    o = sorted(range(len(noise)), key=lambda i: noise[i])
    nx = [noise[i] for i in o]
    a2.plot(nx, [s1[i] for i in o], "o-",  color="tab:blue",   label="shaft, 1 mm")
    a2.plot(nx, [s2[i] for i in o], "o--", color="tab:blue",   label="shaft, 2 mm")
    a2.plot(nx, [t1[i] for i in o], "s-",  color="tab:green",  label="tip, 1 mm")
    a2.plot(nx, [t2[i] for i in o], "s--", color="tab:green",  label="tip, 2 mm")
    a2.axhline(e4["verdict"]["typical_dropout_s"], color="tab:red", ls="--",
               label="simulated dropout duration")
    a2.set_xlabel("annotation noise (mm, 1 sigma)")
    a2.set_ylabel("extrapolation horizon (s)")
    a2.set_title("Coasting horizon (R = 320 mm, 1 s fit window)")
    a2.grid(alpha=.3); a2.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "fig4_chain_horizon.png", dpi=120)
    plt.close(); print("fig4_chain_horizon.png")

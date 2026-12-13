import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42})
r = json.load(open("/home/claude/ctf/rev/dt_est2.json")); Rs = np.array(r["Rsim"]); ks = r["ks"]; M = r["M"]; tau = r["tau"]; bl = r["blocks"]
t = np.arange(1, Rs.shape[0] + 1) * 0.05
fig, (a, b) = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={"width_ratios": [2.2, 1]})
cols = ["#1f6fd1", "#5b8fd9", "#97b6e6", "#c6d6f0"]
for c, k in zip(cols, [10, 20, 30, 40]):
    a.plot(t, Rs[:, k - 1], color=c, lw=1.4, label=f"k = {k}")
    a.plot([m * 0.025 for m in M], [r["Ro"][str(m)][k - 1] for m in M], "o", color=c, ms=4, mec="#1a1a1a", mew=0.5)
a.set_xlim(0, 2.2); a.set_xlabel("Time lag (KS time units)"); a.set_ylabel("Lag correlation of Fourier mode")
a.set_title("(a) Official data (dots, nominal Δt = 0.025) on simulated KS (lines)", loc="left", fontsize=8.5, weight="bold")
a.legend(frameon=False, fontsize=7.5, loc="lower left"); a.grid(color="#e8e8e8", lw=0.6)
for s in ("top", "right"): a.spines[s].set_visible(False)
b.errorbar([0], [np.mean(bl)], yerr=[np.std(bl, ddof=1)], fmt="o", color="#1f6fd1", capsize=4)
b.plot(np.zeros(len(bl)) + 0.15, bl, "o", color="#b9b9b3", ms=4)
b.axhline(0.025, color="#8a8a8a", ls="--", lw=1); b.text(0.42, 0.0253, "nominal 0.025", fontsize=7.5, color="#555555", va="bottom")
b.set_xlim(-0.4, 1.0); b.set_xticks([]); b.set_ylim(0.015, 0.035); b.set_ylabel("Estimated sampling interval")
b.set_title("(b) Five 2,000-snapshot blocks", loc="left", fontsize=8.5, weight="bold")
for s in ("top", "right"): b.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("Figure_3.pdf", bbox_inches="tight"); fig.savefig("Figure_3.png", dpi=400, bbox_inches="tight")
print(tau, np.mean(bl), np.std(bl, ddof=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42})
INK, QUIET, EDGE, ACC = "#1a1a1a", "#555555", "#8a8a8a", "#1f6fd1"

# ---------------- Fig. 1: pipeline ----------------
plt.rcParams["font.size"] = 7.0
fig, ax = plt.subplots(figsize=(7.5, 3.3)); ax.set_xlim(0, 760); ax.set_ylim(36, 356); ax.axis("off")
def box(x, y, w, h, main=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=7",
                 fc=(0.12, 0.44, 0.82, 0.10) if main else "white", ec=ACC if main else EDGE, lw=1.6 if main else 1.0))
def arrow(x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.0, mutation_scale=9))
x1, w1, x2, w2, x3, w3, x4, w4 = 10, 112, 146, 168, 338, 208, 570, 180
ys = [300, 236, 172, 108, 44]; rh = 48; top, bot = 348, 44
rows = [("Field, clean", "no filter", "Spectral IFM", "3 complex coefficients per k"),
        ("Field, noisy", "reflected Wiener filter", "Flux-form IFM", "quadratic terms of flux form"),
        ("ODE, clean", "no filter", "Dense IFM", "Newton solve at each step"),
        ("ODE, noisy, scarce", "filter for the first guess", "Output-error shooting", "RK4 segments on raw data"),
        ("ODE, noisy, rich", "temporal Wiener filter", "Candidate pool", "IV, IV with lag 3, weak form")]
box(x1, bot, w1, top - bot); box(x4, bot, w4, top - bot, main=True)
ax.text(x1 + w1 / 2, top - 26, "Training\nrecord", ha="center", va="center", weight="bold", color=INK, fontsize=8.2)
ax.text(x1 + w1 / 2, top - 82, "noise test\nfrom the\nspectrum", ha="center", va="center", color=QUIET)
for y, (a, b, c, d) in zip(ys, rows):
    box(x2, y, w2, rh); box(x3, y, w3, rh)
    ax.text(x2 + w2 / 2, y + 31, a, ha="center", va="center", weight="bold", color=INK)
    ax.text(x2 + w2 / 2, y + 14, b, ha="center", va="center", color=QUIET)
    ax.text(x3 + w3 / 2, y + 31, c, ha="center", va="center", weight="bold", color=INK)
    ax.text(x3 + w3 / 2, y + 14, d, ha="center", va="center", color=QUIET)
    arrow(x1 + w1, x2, y + rh / 2); arrow(x2 + w2, x3, y + rh / 2); arrow(x3 + w3, x4, y + rh / 2)
cx = x4 + w4 / 2
ax.text(cx, top - 26, "Stationarity\ncheck", ha="center", va="center", weight="bold", color=INK, fontsize=8.2)
ax.text(cx, top - 100, "reject blow-up or a\nfree-run spread outside\n0.5–2× the data", ha="center", va="center", color=INK)
ax.text(cx, top - 170, "keep the lowest\n20-step error", ha="center", va="center", color=INK)
ax.text(cx, top - 230, "forecast by\nimplicit rollout", ha="center", va="center", color=INK)
fig.savefig("Figure_1.pdf", bbox_inches="tight"); fig.savefig("Figure_1.png", dpi=400, bbox_inches="tight"); plt.close(fig)

# ---------------- Fig. 2: composite scores ----------------
plt.rcParams["font.size"] = 8.5
ks = {"IFM (this work)": 82.53, "Reservoir": 18.88, "LSTM": 15.61, "ODE-LSTM": 11.85, "DeepONet": 6.99, "KAN": 6.54,
      "SINDy": -3.00, "Opt DMD": -11.04, "FNO": -18.51, "PyKoopman": -20.11, "HigherOrder DMD": -25.23,
      "NeuralODE": -33.46, "Spacetime": -45.58}
lz = {"IFM (this work)": 73.19, "IFM, hidden test": 66.49, "LSTM": 64.54, "DeepONet": 57.80, "Reservoir": 54.87,
      "KAN": 47.28, "ODE-LSTM": 41.67, "Spacetime": 39.46, "Opt DMD": 20.62, "FNO": 20.51, "SINDy": 19.19,
      "PyKoopman": 8.33, "NeuralODE": 3.38, "HigherOrder DMD": 0.94, "PINN": -8.48}
fig, axs = plt.subplots(1, 2, figsize=(7.5, 4.4), sharex=True)
for ax, (name, d) in zip(axs, [("(a) Kuramoto–Sivashinsky", ks), ("(b) Lorenz", lz)]):
    items = sorted(d.items(), key=lambda kv: kv[1])
    for i, (m, v) in enumerate(items):
        c = ACC if m.startswith("IFM") else "#b9b9b3"; a = 0.55 if "hidden" in m else 1.0
        ax.barh(i, v, color=c, alpha=a, height=0.62)
        ax.text(max(v, 0) + 2, i, f"{v:.1f}".replace("-", "\u2212"), va="center", fontsize=7.5, color=INK if m.startswith("IFM") else QUIET,
                weight="bold" if m.startswith("IFM") else "normal")
    ax.set_yticks(range(len(items))); ax.set_yticklabels([m for m, _ in items], fontsize=7.8)
    for t, (m, _) in zip(ax.get_yticklabels(), items):
        if m.startswith("IFM"): t.set_fontweight("bold")
    ax.axvline(0, color=EDGE, lw=0.9); ax.set_xlim(-55, 100)
    if "Lorenz" in name:
        ax.axvline(83.8, color="#8a8a8a", ls="--", lw=0.9)
        ax.text(82.0, 1.0, "best Kaggle entry\n\u2248 83.8 (some use\nthe equations)", ha="right", va="center", fontsize=6.5, color="#555555")
    ax.set_title(name, fontsize=9.5, loc="left", weight="bold")
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color="#e5e5e5", lw=0.7); ax.set_axisbelow(True)
fig.supxlabel("Composite score (mean of E1–E12, public test files)", fontsize=8.5)
fig.tight_layout()
fig.savefig("Figure_2.pdf", bbox_inches="tight"); fig.savefig("Figure_2.png", dpi=320, bbox_inches="tight"); plt.close(fig)
print("ok")

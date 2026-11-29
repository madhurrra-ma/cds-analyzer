"""Poster figures from the current project data (PARAM Ananta hardware-counter dataset and model evaluation)."""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(PROJECT))
from cds import analysis, service  # noqa: E402

ALG = ["LL_LAZY", "LL_OPTIK", "LL_PUGH", "LL_HARRIS_OPT", "LL_OPTIK_GL", "LL_COUPLING"]
COL = {"LL_LAZY": "#1f4e9c", "LL_OPTIK": "#1aa3a3", "LL_PUGH": "#f08a3c", "LL_HARRIS_OPT": "#7b4fb3",
       "LL_OPTIK_GL": "#6aa84f", "LL_COUPLING": "#d9468a"}
MK = {"LL_LAZY": "o", "LL_OPTIK": "s", "LL_PUGH": "^", "LL_HARRIS_OPT": "D", "LL_OPTIK_GL": "v", "LL_COUPLING": "x"}
INK, MUTED, GRID = "#1b2a41", "#5b6b82", "#e3e8ef"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#9aa7b8", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "axes.grid": True, "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False})

data = service.load_data("cluster_hw")
agg = data["agg"]
cond = (agg.initial_size == 1024) & (agg.workload == 0) & (agg.update_rate == 10)
sel = agg[cond]
THR = [1, 2, 4, 8, 16, 24, 32]

# ---------------------------------------------------------------- Fig: hardware counters vs threads
fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
panels = [("ipc", "Instructions per cycle (IPC)", False), ("cycles_per_op", "CPU cycles per operation", True),
          ("cache_misses_per_op", "LLC misses per operation", True)]
for ax, (col, title, log) in zip(axes, panels):
    for a in ALG:
        s = sel[sel.algorithm == a].sort_values("threads")
        y = s[col].clip(lower=1e-3) if col == "cache_misses_per_op" else s[col]
        ax.plot(s.threads, y, marker=MK[a], color=COL[a], lw=2.2, ms=7, label=a)
    ax.set_title(title, fontsize=15)
    ax.set_xlabel("Threads")
    ax.set_xticks(THR)
    if log:
        ax.set_yscale("log")
    if col == "cache_misses_per_op":
        ax.axvspan(20, 33, color="#f6d7e4", alpha=0.45, lw=0)
        ax.text(26.5, 1.6e-3, "LLC misses\nappear only\nat 24+ threads", ha="center", fontsize=10.5, color="#8a2b58")
fig.legend(*axes[0].get_legend_handles_labels(), ncol=6, fontsize=11.5, frameon=False, loc="lower center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / "fig_hw_counters.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- Fig: scaling decomposition at 32 threads
dec = analysis.scaling_decomposition(agg)
d = dec[(dec.initial_size == 1024) & (dec.workload == 0) & (dec.update_rate == 10) & (dec.threads == 32)].set_index("algorithm").loc[ALG]
fig, ax = plt.subplots(figsize=(8.2, 4.8))
x = np.arange(len(ALG))
w = 0.38
b1 = ax.bar(x - w / 2, d.work_growth, w, color="#f08a3c", label="instructions / op (extra work: spinning, retries)")
b2 = ax.bar(x + w / 2, d.stall_growth, w, color="#1f4e9c", label="cycles / instruction (stalls)")
ax.set_yscale("log")
ax.set_ylim(0.8, 40)
ax.axhline(1, color=MUTED, lw=1, ls="--")
for bars, vals in ((b1, d.work_growth), (b2, d.stall_growth)):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.08, f"{v:.2f}×", ha="center", va="bottom", fontsize=10.5, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([a.replace("LL_", "") for a in ALG], fontsize=11.5)
ax.set_ylabel("Growth from 1 to 32 threads")
ax.legend(fontsize=10.5, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(OUT / "fig_decomposition.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- Fig: mid-review RF vs final hybrid model
ev = json.loads((PROJECT / "models" / "throughput_model.evaluation.json").read_text(encoding="utf-8"))
schemes = ["Random 5-fold", "Unseen list size", "Unseen thread count", "Unseen update rate"]
rf = [1.04, 10.75, 1.64, 1.06]      # earlier notebook: random forest, raw inputs (models/throughput_model.EVALUATION.md)
hy = [1.07, 1.51, 1.12, 1.08]       # selected: Ridge + gradient boosting, Model B
fig, ax = plt.subplots(figsize=(8.2, 4.8))
x = np.arange(len(schemes))
r1 = ax.bar(x - w / 2, rf, w, color="#b9c3d1", label="Mid-review: Random Forest")
r2 = ax.bar(x + w / 2, hy, w, color="#0f7c80", label="Final: Ridge + gradient boosting (Model B)")
ax.set_yscale("log")
ax.set_ylim(0.9, 20)
for bars, vals in ((r1, rf), (r2, hy)):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.06, f"{v:.2f}×", ha="center", va="bottom", fontsize=11, color=INK,
                fontweight="bold" if bars is r2 else "normal")
ax.set_xticks(x)
ax.set_xticklabels(["Random\n5-fold", "Unseen\nlist size", "Unseen\nthread count", "Unseen\nupdate rate"], fontsize=11.5)
ax.set_ylabel("Typical error factor (lower is better)")
ax.legend(fontsize=10.5, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "fig_model_vs_rf.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- numbers quoted on the poster
s32 = sel[sel.threads == 32].set_index("algorithm")
s1 = sel[sel.threads == 1].set_index("algorithm")
print("IPC 1->32:", {a: (round(s1.ipc[a], 2), round(s32.ipc[a], 2)) for a in ALG})
print("decomp:", d[["speedup", "cycle_growth", "work_growth", "stall_growth"]].round(2).to_dict("index"))
print("misses/op 16 vs 24:", sel[sel.threads.isin([16, 24])].pivot_table(index="threads", columns="algorithm", values="cache_misses_per_op").round(3).to_dict())
print("eval keys:", list(ev)[:12])

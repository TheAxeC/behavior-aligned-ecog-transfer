"""
End-to-end pipeline flowchart (Figure 1). Left to right:
raw ECoG on heterogeneous (non-corresponding) grids -> filterbank band-power features ->
PRIVATE per-subject behavior-aligned spatial filter phi_i -> SHARED finger-motor component space ->
SHARED TCN decoder g -> one of the two transfer regimes -> continuous 5-finger trajectories.

Every stage carries the data it is fitted on, because the two places target labels enter are what the
figure has to make visible: they estimate the TARGET alignment in BOTH regimes, and they additionally
update the shared decoder in the minimal-calibration regime only. Neither regime is label-free.
Message: only phi_i is subject-specific; g is shared, so f_i = g . phi_i and the alignment crosses the
grid gap.

    python3 -m experiments.plot_method   # writes results/interp/method_overview.png
"""
import os
import numpy as np
import scipy.io as sio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DATA = os.path.expanduser("~/data/stanford_fingerflex/{c}/{c}_fingerflex.mat")
OUT = os.path.join(os.path.dirname(__file__), "..", "results", "interp")
FCOL = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]
FING = ["thumb", "index", "middle", "ring", "little"]
FIT = "#5a5a5a"          # colour of the "fitted on" annotations
plt.rcParams.update({"font.size": 12})


def grid_xy(c):
    L = np.asarray(sio.loadmat(DATA.format(c=c))['locs'], float)
    return L[:, 1], L[:, 2]


def flex_snip(c, n=320):
    y = np.asarray(sio.loadmat(DATA.format(c=c))['flex'], float)[::40]
    s = 4000 // 40
    return y[s:s + n]


def box(ax, x, y, w, h, text, fc, fs=11, ec="#333", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.02",
                                fc=fc, ec=ec, lw=1.6, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, weight=weight)


def arrow(ax, x0, y0, x1, y1, lw=2.0, style="-|>", color="#3b3b3b"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=20,
                                 lw=lw, color=color, zorder=1, shrinkA=0, shrinkB=0))


def fitnote(ax, x, text):
    """The 'fitted on' strip under a stage."""
    ax.text(x, 0.345, text, ha="center", va="top", fontsize=10, color=FIT, zorder=3)


def run():
    os.makedirs(OUT, exist_ok=True)
    fig = plt.figure(figsize=(16.5, 6.0))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    cy = 0.66                       # vertical centre of the flow
    rows = [0.84, 0.66, 0.48]       # two source subjects and one target
    hy = 0.975                      # stage header row

    stages = [(0.075, "Raw ECoG"), (0.235, "Band-power features"), (0.395, "Private alignment"),
              (0.555, "Shared component space"), (0.705, "Shared decoder"),
              (0.845, "Transfer regime"), (0.955, "Output")]
    for x, t in stages:
        ax.text(x, hy, t, ha="center", fontsize=12.5, weight="bold", color="#1a1a1a")

    # ---- Stage 1: heterogeneous grids -------------------------------------------------
    subs = list(zip(["zt", "wc", "mv"], rows, ["source", "source", "target"]))
    for c, yc, role in subs:
        gx, gy = grid_xy(c)
        a = fig.add_axes([0.018, yc - 0.075, 0.115, 0.15]); a.axis("off")
        col = "#3b6fb0" if role == "source" else "#c0392b"
        a.scatter(gx, gy, s=11, c=col, edgecolors="k", linewidths=0.4)
        a.set_title(f"subject {c} ({role})", fontsize=10.5, pad=2)
        a.set_aspect("equal")
        arrow(ax, 0.136, yc, 0.176, yc)
    fitnote(ax, 0.075, "clinically placed grids;\nno channel or geometric\ncorrespondence")

    # ---- Stage 2: filterbank features -------------------------------------------------
    for yc in rows:
        box(ax, 0.176, yc - 0.058, 0.118, 0.116,
            "filterbank $\\Phi$\n24 bands, 2-300 Hz\nHilbert env., 100 Hz", "#eceff4", fs=10)
        arrow(ax, 0.294, yc, 0.336, yc)
    fitnote(ax, 0.235, "fixed signal processing;\nnothing is fitted here")

    # ---- Stage 3: private behavior-aligned filter -------------------------------------
    for yc, role in zip(rows, ["source", "source", "target"]):
        ec = "#3b6fb0" if role == "source" else "#c0392b"
        box(ax, 0.336, yc - 0.058, 0.118, 0.116,
            r"$\varphi_i$" + "\nbehavior-aligned\nspatial filter", "#fbe2cf", fs=10.5, ec=ec)
        arrow(ax, 0.454, yc, 0.492, cy)
    fitnote(ax, 0.395, "fitted per subject on that\nsubject's own recording and\nLABELED behavior")

    # ---- Stage 4: shared finger-motor component space ---------------------------------
    box(ax, 0.492, 0.415, 0.128, 0.49, "", "#e6f0fa")
    for i, (col, nm) in enumerate(zip(FCOL, FING)):
        yy = 0.462 + i * 0.089
        ax.add_patch(plt.Circle((0.518, yy), 0.0105, color=col, ec="k", lw=0.5, zorder=3))
        ax.text(0.538, yy, f"{nm} axes", ha="left", va="center", fontsize=10.5,
                color="#1a1a1a", zorder=3)
    arrow(ax, 0.620, cy, 0.655, cy)
    fitnote(ax, 0.555, "$D = 5R$ axes, the same for\nevery subject by construction")

    # ---- Stage 5: shared TCN decoder --------------------------------------------------
    box(ax, 0.655, cy - 0.105, 0.104, 0.21,
        "shared TCN\ndecoder $g$\n(dilated causal\nconvolutions)", "#dcefe2", fs=10.5)
    arrow(ax, 0.759, cy, 0.792, 0.775)
    arrow(ax, 0.759, cy, 0.792, 0.545)
    fitnote(ax, 0.705, "trained once on the pooled\nSOURCE subjects; carries no\nsubject-specific parameter")

    # ---- Stage 6: the two transfer regimes --------------------------------------------
    box(ax, 0.792, 0.715, 0.116, 0.12,
        "frozen decoder\n$g$ not updated", "#f2f2f2", fs=10.5)
    box(ax, 0.792, 0.485, 0.116, 0.12,
        "minimal calibration\n$g$ fine-tuned on a\nshort target segment", "#ffeaea", fs=9.5,
        ec="#c0392b")
    arrow(ax, 0.908, 0.775, 0.930, cy)
    arrow(ax, 0.908, 0.545, 0.930, cy)
    fitnote(ax, 0.845, "the ONLY difference: whether\ntarget labels also update $g$")

    # ---- Stage 7: predicted finger trajectories ---------------------------------------
    a = fig.add_axes([0.928, cy - 0.20, 0.068, 0.40]); a.axis("off")
    Y = flex_snip("zt"); Y = (Y - Y.min(0)) / (np.ptp(Y, axis=0) + 1e-9)
    for i in range(5):
        a.plot(Y[:, i] * 0.85 + i, color=FCOL[i], lw=1.3)
    a.text(0.5, -0.05, "5-finger\ntrajectories", transform=a.transAxes, ha="center",
           va="top", fontsize=10.5)

    # ---- bottom banner ----------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((0.03, 0.055), 0.94, 0.10,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc="#f4f4f4", ec="#aaa", lw=1.2))
    ax.text(0.5, 0.128,
            r"$f_i = g \circ \varphi_i$ (composition: $\varphi_i$ first, then $g$). "
            r"Only the alignment $\varphi_i$ is subject-specific; the decoder $g$ is shared.",
            ha="center", va="center", fontsize=12)
    ax.text(0.5, 0.085,
            "Target labels enter twice, at $\\varphi_t$ in both regimes and at $g$ in "
            "minimal calibration only, so neither regime is label-free or calibration-free.",
            ha="center", va="center", fontsize=12)

    p = os.path.join(OUT, "method_overview.png")
    fig.savefig(p, dpi=170, bbox_inches="tight"); print("wrote", p)


if __name__ == "__main__":
    run()

"""
Hyperparameter sweep curves (Supplementary Figure S1): accuracy and calibration cost against the number
of filter ranks R, the TCN dilation range, and the decoder width.

The point of the figure is the comparison against the seed-to-seed spread. A 12-seed run of the reference
configuration has SD 0.013 on the seven-subject mean, so any difference smaller than that band is noise,
which is why the dilation axis is reported as flat and only R shows a real optimum.

    python3 -m experiments.plot_hparam   # writes results/interp/hparam_sweep.png
"""
import os, csv, glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(RESULTS, "interp")
SEED_SD = 0.013                       # 12-seed SD of the seven-subject fine-tuned mean
plt.rcParams.update({"font.size": 11})


def load():
    """One record per swept configuration, averaged over the seven target subjects."""
    out = []
    for p in sorted(glob.glob(os.path.join(RESULTS, "ward_hparam_*.csv")),
                    key=lambda x: int(os.path.basename(x).split("_")[-1][:-4])):
        rows = list(csv.DictReader(open(p)))
        r0 = rows[0]
        mean = lambda k: float(np.mean([float(r[k]) for r in rows]))
        out.append(dict(axis=r0["axis"], R=int(r0["R"]), D=int(r0["D"]),
                        width=int(r0["width"]), dil=int(r0["max_dilation"]),
                        params=int(r0["params"]), ft=mean("xsub_ft"), zs=mean("xsub_zs"),
                        pretrain=mean("pretrain_s"), finetune=mean("finetune_s")))
    return out


def panel(ax, recs, key, xlabel, logx, ref_value):
    recs = sorted(recs, key=lambda r: r[key])
    x = [r[key] for r in recs]
    ax.plot(x, [r["ft"] for r in recs], "o-", color="#1f77b4", lw=2, label="minimal calibration")
    ax.plot(x, [r["zs"] for r in recs], "s--", color="#7fa8d0", lw=1.6, label="frozen decoder")
    best = max(recs, key=lambda r: r["ft"])
    ax.fill_between([min(x), max(x)], best["ft"] - SEED_SD, best["ft"] + SEED_SD,
                    color="#1f77b4", alpha=0.12, lw=0)
    ax.axvline(ref_value, color="#c0392b", ls=":", lw=1.4)
    if logx:
        ax.set_xscale("log", base=2)
        ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x])
    else:
        ax.set_xticks(x)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0.28, 0.62)
    ax.grid(alpha=0.25)

    cost = ax.twinx()
    cost.plot(x, [r["finetune"] for r in recs], "^-", color="#2ca02c", lw=1.4, alpha=0.8)
    cost.set_ylim(0, 6)
    cost.tick_params(axis="y", colors="#2ca02c")
    return cost


def run():
    os.makedirs(OUT, exist_ok=True)
    recs = load()
    ref = [r for r in recs if r["axis"] == "ref"][0]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    c0 = panel(axes[0], [r for r in recs if r["axis"] in ("R", "ref")], "R",
               "filter ranks per finger $R$  ($D = 5R$)", False, ref["R"])
    c1 = panel(axes[1], [r for r in recs if r["axis"] in ("dilation", "ref")], "dil",
               "maximum TCN dilation", True, ref["dil"])
    c2 = panel(axes[2], [r for r in recs if r["axis"] in ("width", "ref")], "width",
               "decoder width", True, ref["width"])

    axes[0].set_ylabel("cross-subject mean $r$")
    c2.set_ylabel("calibration fine-tune (s)", color="#2ca02c")
    for c in (c0, c1):
        c.set_yticklabels([])
    axes[0].legend(loc="lower right", fontsize=9, framealpha=0.9)
    axes[1].text(0.5, 0.06, "shaded band: 12-seed SD of the reference run (0.013)",
                 transform=axes[1].transAxes, ha="center", fontsize=9, color="#444")

    fig.tight_layout()
    p = os.path.join(OUT, "hparam_sweep.png")
    fig.savefig(p, dpi=170, bbox_inches="tight")
    print("wrote", p)


if __name__ == "__main__":
    run()

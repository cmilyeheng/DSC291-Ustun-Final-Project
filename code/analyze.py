"""Turn raw LIME runs into stability metrics, figures and LaTeX tables.

Usage: python analyze.py ../results ../paper/figures
"""
import itertools
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RES, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
DATASETS = ["adult", "cancer", "imdb"]
LABEL = {"adult": "Adult (tabular)", "cancer": "Breast cancer (tabular)", "imdb": "IMDB (text)"}
COLOR = {"adult": "#2a78d6", "cancer": "#eb6834", "imdb": "#1baf7a"}  # validated categorical slots 1-3
MARK = {"adult": "o", "cancer": "s", "imdb": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
K = 5

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def jacc(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def config_metrics(g):
    """Stability metrics for one (instance, sigma, N) cell across seeds."""
    sets = [set(s.feature) for _, s in g.groupby("seed")]
    top1 = [s.sort_values("rank").feature.iloc[0] for _, s in g.groupby("seed")]
    pairs = list(itertools.combinations(range(len(sets)), 2))
    j = np.mean([jacc(sets[a], sets[b]) for a, b in pairs])
    t1 = np.mean([top1[a] == top1[b] for a, b in pairs])
    pdiff = np.mean([sets[a] != sets[b] for a, b in pairs])
    # sign flips: features seen in >= 2 seeds whose weight sign is not constant
    sg = g.groupby("feature").weight.agg(lambda w: (len(w) >= 2, (np.sign(w).nunique() > 1)))
    seen = [f for f, (ok, _) in sg.items() if ok]
    flip = np.mean([sg[f][1] for f in seen]) if seen else 0.0
    counts = g.feature.value_counts()
    consensus = set(counts.index[:K])
    # held-out evaluation for the cheap diagnostics: seeds 0-1 form the diagnostic,
    # seeds 2-9 (28 pairs) form the reference stability they try to predict
    ev = [(a, b) for a, b in pairs if a >= 2 and b >= 2]
    jac_eval = np.mean([jacc(sets[a], sets[b]) for a, b in ev])
    top1_eval = np.mean([top1[a] == top1[b] for a, b in ev])
    score_diag = g[g.seed <= 1].groupby("seed").score.first().mean()
    return pd.Series(dict(jaccard=j, top1_agree=t1, pair_diff=pdiff, sign_flip=flip, score=g.score.mean(),
                          n_distinct=g.feature.nunique(),
                          j01=jacc(sets[0], sets[1]), score_diag=score_diag,
                          jac_eval=jac_eval, top1_eval=top1_eval,
                          consensus=json.dumps(sorted(consensus))))


def main():
    raw = pd.concat([pd.read_csv(f"{RES}/{d}.csv") for d in DATASETS if os.path.exists(f"{RES}/{d}.csv")])
    present = [d for d in DATASETS if d in raw.dataset.unique()]
    cols = ["dataset", "instance", "sigma_mult", "n_samples"]
    m = raw.groupby(cols).apply(config_metrics, include_groups=False).reset_index()
    m.to_csv(f"{RES}/metrics.csv", index=False)
    summary = {}

    # ---- Fig 1: heatmaps of mean Jaccard over (sigma, N) ----
    fig, axes = plt.subplots(1, len(present), figsize=(6.75, 1.9), sharey=True)
    axes = np.atleast_1d(axes)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    for ax, d in zip(axes, present):
        p = m[m.dataset == d].pivot_table(index="sigma_mult", columns="n_samples", values="jaccard")
        ax.grid(False)
        im = ax.imshow(p.values, cmap=cmap, vmin=0.3, vmax=1.0, aspect="auto", origin="lower")
        for (i, jx), v in np.ndenumerate(p.values):
            ax.text(jx, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if v > 0.72 else INK)
        ax.set_xticks(range(p.shape[1]), p.columns)
        ax.set_yticks(range(p.shape[0]), [f"{s:g}×" for s in p.index])
        ax.set_title(LABEL[d], fontsize=8, color=INK)
        ax.set_xlabel("perturbation samples $N$")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("kernel width (× default)")
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("seed-to-seed Jaccard (top-5)")
    cb.outline.set_visible(False)
    fig.savefig(f"{FIG}/heatmap_jaccard.pdf")
    plt.close(fig)

    # ---- Fig 2: stability vs N at default width (median + IQR band) ----
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.7))
    for metric, ax, yl in [("jaccard", axes[0], "Jaccard (top-5)"),
                           ("top1_agree", axes[1], "top-1 agreement")]:
        for d in present:
            s = m[(m.dataset == d) & (m.sigma_mult == 1.0)].groupby("n_samples")[metric]
            med, lo, hi = s.median(), s.quantile(.25), s.quantile(.75)
            ax.fill_between(med.index, lo, hi, color=COLOR[d], alpha=0.15, lw=0)
            ax.plot(med.index, med.values, color=COLOR[d], lw=1.5, marker=MARK[d], ms=4,
                    label=LABEL[d].split(" (")[0])
        ax.set_xscale("log")
        ax.set_xticks([500, 1000, 2000, 5000], ["500", "1k", "2k", "5k"])
        ax.minorticks_off()
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("$N$")
        ax.set_title(yl, fontsize=8, color=INK)
    axes[0].legend(loc="lower right", fontsize=6.5, handlelength=1.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(f"{FIG}/stability_vs_n.pdf")
    plt.close(fig)

    # ---- Fig 3: cross-width disagreement vs seed noise (N = 5000) ----
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    nmax = m.n_samples.max()
    def consensus(r):
        return set(r.feature.value_counts().index[:K])

    for d in present:
        rd = raw[(raw.dataset == d) & (raw.n_samples == nmax)]
        ref_r = rd[(rd.sigma_mult == 1.0) & (rd.seed >= 5)]
        ref = {i: consensus(g) for i, g in ref_r.groupby("instance")}
        xs, ys = [], []
        for sm, g in rd[rd.seed < 5].groupby("sigma_mult"):
            cs = {i: consensus(gi) for i, gi in g.groupby("instance")}
            ys.append(np.mean([jacc(cs[i], ref[i]) for i in cs]))
            xs.append(sm)
        ax.plot(xs, ys, color=COLOR[d], lw=1.5, marker=MARK[d], ms=4, label=LABEL[d].split(" (")[0])
        summary[f"{d}_crosswidth"] = dict(zip([str(x) for x in xs], [round(y, 3) for y in ys]))
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["¼×", "½×", "1×", "2×", "4×"])
    ax.minorticks_off()
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("kernel width (× default)")
    ax.set_ylabel("Jaccard vs. default width")
    ax.legend(fontsize=6.5, loc="lower center", ncol=3, handlelength=1.5)
    fig.savefig(f"{FIG}/cross_width.pdf")
    plt.close(fig)

    # ---- Fig 4: cheap diagnostics from seeds 0-1 vs. stability on held-out seeds 2-9 ----
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.7), sharey=True)
    for d in present:
        md = m[m.dataset == d]
        axes[0].scatter(md.score_diag, md.jac_eval, s=3, color=COLOR[d], alpha=0.35, lw=0)
        jit = md.j01 + np.random.RandomState(0).uniform(-.02, .02, len(md))
        axes[1].scatter(jit, md.jac_eval, s=3, color=COLOR[d], alpha=0.35, lw=0, label=LABEL[d].split(" (")[0])
        summary[f"{d}_spearman_score_vs_jacc"] = round(spearmanr(md.score_diag, md.jac_eval)[0], 3)
        summary[f"{d}_spearman_j01_vs_jacc"] = round(spearmanr(md.j01, md.jac_eval)[0], 3)
    axes[0].set_xlabel("LIME $R^2$ (seeds 0–1)")
    axes[1].set_xlabel("Jaccard, seeds 0 vs. 1")
    axes[0].set_ylabel("Jaccard, seeds 2–9")
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.9))
    leg = fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", ncol=3,
                     fontsize=6.5, markerscale=3, handletextpad=0.2, bbox_to_anchor=(0.5, 1.0))
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    fig.savefig(f"{FIG}/diagnostics.pdf")
    plt.close(fig)

    # ---- Fig 5: example instance selection frequencies (cancer, default, smallest N) ----
    ex_d = "cancer" if "cancer" in present else present[0]
    md = m[(m.dataset == ex_d) & (m.sigma_mult == 1.0) & (m.n_samples == 1000)]
    worst = md.sort_values("jaccard").instance.iloc[len(md) // 4]  # a typical-but-unstable case
    r = raw[(raw.dataset == ex_d) & (raw.instance == worst) & (raw.sigma_mult == 1.0) & (raw.n_samples == 1000)]
    freq = r.feature.value_counts() / r.seed.nunique()
    freq = freq.iloc[:10][::-1]
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    ax.barh(range(len(freq)), freq.values, color=COLOR[ex_d], height=0.7)
    ax.set_yticks(range(len(freq)), freq.index, fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of 10 seeds with feature in top-5")
    ax.grid(axis="y", visible=False)
    fig.savefig(f"{FIG}/example_instance.pdf")
    plt.close(fig)
    summary["example"] = dict(dataset=ex_d, instance=int(worst), freq=freq[::-1].round(2).to_dict())

    # ---- Report card table ----
    rows = []
    for d in present:
        for n in sorted(m.n_samples.unique()):
            md = m[(m.dataset == d) & (m.sigma_mult == 1.0) & (m.n_samples == n)]
            rows.append(dict(dataset=d, N=n, jaccard=md.jaccard.mean(), pair_diff=md.pair_diff.mean(),
                             top1=md.top1_agree.mean(), flip=md.sign_flip.mean(),
                             unstable=(md.top1_agree < 1).mean(), score=md.score.mean()))
    rc = pd.DataFrame(rows)
    rc.to_csv(f"{RES}/report_card.csv", index=False)
    # sigma sensitivity at N max
    sig = m[m.n_samples == nmax].groupby(["dataset", "sigma_mult"])[["jaccard", "score"]].mean().reset_index()
    sig.to_csv(f"{RES}/sigma_effect.csv", index=False)
    with open(f"{RES}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print(rc.round(3).to_string())
    print(sig.round(3).to_string())
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()

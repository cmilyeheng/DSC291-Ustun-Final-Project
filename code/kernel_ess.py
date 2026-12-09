"""Kernel effective sample size (tabular + text) and correlated-feature statistics.

ESS fraction = (sum w)^2 / (N * sum w^2): 1.0 means the kernel weights every
perturbation equally (no locality).

Correlation statistics (breast cancer, default width, N = 5000): for every test
instance whose top-ranked feature differs across seeds, take each pair of features
that appeared as top-1 and record their absolute Pearson correlation on the
training data; compare with the distribution over all feature pairs.

Usage: python kernel_ess.py ../results   (writes ../results/kernel_and_corr.json)
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd
import sklearn.metrics
from lime.lime_text import IndexedString

from datasets_models import load_task
from lime_stability import SIGMA_MULTS, make_explainer

RES = sys.argv[1]
N_ESS = 2000      # perturbations per instance for the ESS estimate
N_ESS_INST = 10   # instances per dataset for the ESS estimate
out = {}


def ess_fraction(w):
    return float(w.sum() ** 2 / (len(w) * (w ** 2).sum()))


# ---- tabular ESS: replicate LIME's sampling + distance computation ----
for name in ["adult", "cancer"]:
    task = load_task(name, 30)
    for m in SIGMA_MULTS:
        ex = make_explainer(task, m)
        ex.random_state = np.random.RandomState(0)
        fr = []
        for x in task["instances"][:N_ESS_INST]:
            data, _ = ex._LimeTabularExplainer__data_inverse(x, N_ESS)
            scaled = (data - ex.scaler.mean_) / ex.scaler.scale_
            d = sklearn.metrics.pairwise_distances(scaled, scaled[0].reshape(1, -1)).ravel()
            fr.append(ess_fraction(ex.base.kernel_fn(d)))
        out[f"{name}_ess_{m}"] = round(float(np.mean(fr)), 3)

# ---- text ESS: LIME's word-removal sampling + cosine distance ----
task = load_task("imdb", 30)
for m in SIGMA_MULTS:
    ex = make_explainer(task, m)
    fr = []
    for x in task["instances"][:N_ESS_INST]:
        ex.random_state = np.random.RandomState(0)
        s = IndexedString(x, bow=True, split_expression=r"\W+")
        _, _, d = ex._LimeTextExplainer__data_labels_distances(s, task["predict_proba"], N_ESS)
        fr.append(ess_fraction(ex.base.kernel_fn(d)))
    out[f"imdb_ess_{m}"] = round(float(np.mean(fr)), 3)

# ---- correlated-feature statistics for breast cancer ----
cancer = load_task("cancer", 30)
C = pd.DataFrame(cancer["X_train"], columns=cancer["feature_names"]).corr().abs()
raw = pd.read_csv(f"{RES}/cancer.csv")
r = raw[(raw["rank"] == 0) & (raw.sigma_mult == 1.0) & (raw.n_samples == 5000)]
tops = r.groupby("instance").feature.agg(set)
multi = tops[tops.map(len) > 1]
swapped = [C.loc[a, b] for s in multi for a, b in itertools.combinations(sorted(s), 2)]
all_pairs = C.values[np.triu_indices(len(C), 1)]
out["cancer_n_instances_multi_top1"] = int(len(multi))
out["n_pairs"] = len(swapped)
out["median_corr_swapped"] = round(float(np.median(swapped)), 3)
out["frac_swapped_ge_0_7"] = round(float(np.mean(np.array(swapped) >= 0.7)), 3)
out["median_corr_all_pairs"] = round(float(np.median(all_pairs)), 3)
out["cancer_top1_counts"] = r.feature.value_counts().to_dict()

print(json.dumps(out, indent=1))
with open(f"{RES}/kernel_and_corr.json", "w") as fh:
    json.dump(out, fh, indent=1)

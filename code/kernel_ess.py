"""Effective sample size of LIME's kernel weights, and correlated-feature analysis.

ESS fraction = (sum w)^2 / (N * sum w^2): 1.0 means the kernel is flat (no locality).
Usage: python kernel_ess.py ../results
"""
import json
import sys

import numpy as np
import pandas as pd
import sklearn.metrics

from datasets_models import load_task
from lime_stability import SIGMA_MULTS, make_explainer

RES = sys.argv[1]
out = {}
for name in ["adult", "cancer"]:
    task = load_task(name, 30)
    for m in SIGMA_MULTS:
        ex = make_explainer(task, m)
        fr = []
        for x in task["instances"][:10]:
            # replicate LIME's tabular sampling + distance computation
            data, inverse = ex._LimeTabularExplainer__data_inverse(x, 2000)
            scaled = (data - ex.scaler.mean_) / ex.scaler.scale_
            d = sklearn.metrics.pairwise_distances(scaled, scaled[0].reshape(1, -1)).ravel()
            w = ex.base.kernel_fn(d)
            fr.append(w.sum() ** 2 / (len(w) * (w ** 2).sum()))
        out[f"{name}_ess_{m}"] = round(float(np.mean(fr)), 3)

# correlated-feature analysis for breast cancer: are top-1 swaps within the "size" group?
raw = pd.read_csv(f"{RES}/cancer.csv")
size = {f"{p} {q}" for p in ["mean", "worst"] for q in ["radius", "perimeter", "area"]} | \
       {"radius error", "perimeter error", "area error"}
r = raw[(raw["rank"] == 0) & (raw.sigma_mult == 1.0) & (raw.n_samples == 5000)]
tops = r.groupby("instance").feature.agg(set)
multi = tops[tops.map(len) > 1]
out["cancer_n_instances_multi_top1"] = int(len(multi))
out["cancer_frac_multi_top1_all_size_group"] = round(float(multi.map(lambda s: s <= size).mean()), 3)
out["cancer_top1_counts"] = r.feature.value_counts().to_dict()
d = load_task("cancer", 30)
X = pd.DataFrame(d["X_train"], columns=d["feature_names"])
out["corr_worst_radius_perimeter_area"] = X[["worst radius", "worst perimeter", "worst area"]].corr().round(3).values.tolist()
print(json.dumps(out, indent=1))
json.dump(out, open(f"{RES}/kernel_and_corr.json", "w"), indent=1)

"""LIME stability report card: experiment runner.

Explains a fixed set of test instances with LIME across a grid of
  - kernel width multiplier (relative to LIME's default width),
  - number of perturbation samples,
  - random seeds,
and stores the top-K features (with signed weights) and LIME's local
fidelity score (weighted R^2 of the surrogate) for every run.

Usage:
    python lime_stability.py --dataset adult --out results/adult.csv
    python lime_stability.py --dataset cancer --out results/cancer.csv
    python lime_stability.py --dataset imdb --out results/imdb.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.utils import check_random_state

from datasets_models import load_task

SIGMA_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]
N_SAMPLES = [500, 1000, 2000, 5000]
N_SEEDS = 10
TOP_K = 5


def make_explainer(task, sigma_mult):
    """Build a LIME explainer for this task with kernel width = mult * default."""
    if task["kind"] == "tabular":
        from lime.lime_tabular import LimeTabularExplainer
        d = task["X_train"].shape[1]
        default_width = 0.75 * np.sqrt(d)  # LIME's tabular default
        return LimeTabularExplainer(
            task["X_train"],
            feature_names=task["feature_names"],
            categorical_features=task["categorical_idx"],
            class_names=task["class_names"],
            mode="classification",
            discretize_continuous=True,
            kernel_width=sigma_mult * default_width,
            random_state=0,
        )
    from lime.lime_text import LimeTextExplainer
    default_width = 25.0  # LIME's text default
    return LimeTextExplainer(
        class_names=task["class_names"],
        kernel_width=sigma_mult * default_width,
        random_state=0,
    )


def explain_once(task, explainer, x, n_samples, seed):
    rs = check_random_state(seed)
    explainer.random_state = rs
    explainer.base.random_state = rs
    if task["kind"] == "tabular":
        exp = explainer.explain_instance(
            x, task["predict_proba"], num_features=TOP_K,
            num_samples=n_samples, labels=(1,))
        feats = [(task["feature_names"][i], w) for i, w in exp.as_map()[1]]
    else:
        exp = explainer.explain_instance(
            x, task["predict_proba"], num_features=TOP_K,
            num_samples=n_samples, labels=(1,))
        feats = exp.as_list(label=1)
    return feats, float(exp.score)


def run_instance(task, inst_id, x, sigma_mult):
    explainer = make_explainer(task, sigma_mult)
    rows = []
    for n in N_SAMPLES:
        for seed in range(N_SEEDS):
            feats, score = explain_once(task, explainer, x, n, seed)
            for rank, (f, w) in enumerate(feats):
                rows.append(dict(instance=inst_id, sigma_mult=sigma_mult,
                                 n_samples=n, seed=seed, rank=rank,
                                 feature=f, weight=w, score=score))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["adult", "cancer", "imdb"])
    ap.add_argument("--n-instances", type=int, default=30)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=2)
    args = ap.parse_args()

    task = load_task(args.dataset, n_instances=args.n_instances)
    print(f"[{args.dataset}] model test accuracy = {task['test_acc']:.3f}")
    t0 = time.time()
    jobs = [(i, x, m) for i, x in enumerate(task["instances"]) for m in SIGMA_MULTS]
    out = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(run_instance)(task, i, x, m) for i, x, m in jobs)
    df = pd.DataFrame([r for rows in out for r in rows])
    df["dataset"] = args.dataset
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    with open(args.out.replace(".csv", "_meta.txt"), "w") as fh:
        fh.write(f"test_acc={task['test_acc']:.4f}\n")
        fh.write(f"n_features={task['n_features']}\n")
        fh.write(f"model={task['model_name']}\n")
        fh.write(f"runtime_sec={time.time() - t0:.0f}\n")
    print(f"done in {time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()

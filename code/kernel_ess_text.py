"""Kernel effective-sample-size fraction for text LIME (IMDB). Usage: python kernel_ess_text.py ../results"""
import json, sys
import numpy as np
from lime.lime_text import IndexedString
from datasets_models import load_task
from lime_stability import SIGMA_MULTS, make_explainer
RES = sys.argv[1]
task = load_task("imdb", 30)
out = json.load(open(f"{RES}/kernel_and_corr.json"))
for m in SIGMA_MULTS:
    ex = make_explainer(task, m); fr = []
    for x in task["instances"][:10]:
        ex.random_state = np.random.RandomState(0)
        s = IndexedString(x, bow=True, split_expression=r'\W+')
        _, _, d = ex._LimeTextExplainer__data_labels_distances(s, task["predict_proba"], 2000)
        w = ex.base.kernel_fn(d)
        fr.append(w.sum() ** 2 / (len(w) * (w ** 2).sum()))
    out[f"imdb_ess_{m}"] = round(float(np.mean(fr)), 3)
    print(m, out[f"imdb_ess_{m}"])
json.dump(out, open(f"{RES}/kernel_and_corr.json", "w"), indent=1)

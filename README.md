# How Much Should You Trust a LIME Explanation? A Stability Report Card
Emily Cheng (emc027@ucsd.edu), Seongho Kim (sek065@ucsd.edu), UC San Diego

- `lime_stability_paper.pdf`: the paper
- `paper/`: LaTeX source (compile with the official ICML 2024 style files, icml2024.sty / icml2024.bst)
- `code/`: experiment and analysis scripts
- `results/`: raw LIME runs (adult/cancer/imdb .csv) and derived metrics

## Reproduce
```bash
pip install lime scikit-learn pandas matplotlib scipy joblib
# data (breast cancer ships with scikit-learn):
mkdir -p data
curl -L -o data/adult.data      https://raw.githubusercontent.com/shap/shap/master/data/adult.data
curl -L -o data/imdb_train.txt  https://raw.githubusercontent.com/shap/shap/master/data/imdb_train.txt
cd code
python lime_stability.py --dataset adult  --out ../results/adult.csv    # ~5 min on 2 cores
python lime_stability.py --dataset cancer --out ../results/cancer.csv   # ~13 min
python lime_stability.py --dataset imdb   --out ../results/imdb.csv     # ~50 min
python analyze.py ../results ../paper/figures       # stability metrics + all figures
python kernel_ess.py ../results                     # kernel ESS + correlated-feature statistics
python make_numbers.py ../results ../paper/generated  # every number in the paper + report card
```
To regenerate only the figures and numbers from the included results, skip the three `lime_stability.py` runs.

The cheap-diagnostic analysis (paper Sec. 4.3) computes each check from seeds 0-1 and
evaluates it against Jaccard stability on held-out seeds 2-9.

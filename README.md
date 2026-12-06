# How Much Should You Trust a LIME Explanation? A Stability Report Card
Emily Cheng, Seongho Kim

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
python analyze.py ../results ../paper/figures
python kernel_ess.py ../results
python kernel_ess_text.py ../results
python make_numbers.py ../results ../paper/generated
```
To regenerate only the figures and numbers from the included results, skip the three `lime_stability.py` runs.

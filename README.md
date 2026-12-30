# Global Banking Credit Depth & Macroeconomic Prosperity (1995–2025): Leakage-Audited Explainable Multi-Output ML, Conformal Uncertainty, and Dynamic Stress-Testing

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://www.python.org/)
[![Data: CC BY 4.0](https://img.shields.io/badge/Data-World%20Bank%20WDI%20%2F%20IMF%20FSI-orange.svg)](https://data.worldbank.org/)

Reproducible research codebase implementing a **leakage-audited, multi-output machine learning, explainable AI (SHAP), distribution-free conformal prediction, econometric hypothesis testing, and Monte Carlo stress-testing framework** applied to the global banking and macroeconomic panel (**192 economies, 1995–2025, 5,518 country-year records, 30 indicators**).

---

## Key Methodological Highlights

- **Proxy-Leakage & Panel-Split Audit:** Explicitly diagnoses and removes near-identity proxies (`Domestic Credit Private Sector Percent GDP`, `GDP Current USD`, `Income Level`, `Domestic Credit Financial Sector Percent GDP`), accounting identities (`Interest Rate Spread Percent`), and arbitrary entity label-encoding (`Country Name`, `Country Code`).
- **Comprehensive 7-Model Benchmark:** Evaluates Ridge Regression, Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, and MLP Neural Network using unified, leak-free inner `GroupKFold` hyperparameter tuning and signed `log1p` target stabilization.
- **Rigorous Validation Protocols:** 80/20 stratified hold-out, 5-fold and 10-fold K-Fold CV, 5-fold country-level `GroupKFold` CV (unseen economies), temporal out-of-time evaluation (`1995–2019` → `2020–2025`), and 1-year panel-lagged forecasting (`t−1 → t`).
- **Uncertainty & Econometric Tests:** Split Conformal Prediction (90% & 95% PICP, MPIW, Winkler Score), Friedman omnibus test, Holm-corrected Wilcoxon signed-rank tests, Diebold–Mariano tests (HLN-adjusted), Jarque–Bera, Breusch–Pagan, and Durbin–Watson diagnostics.
- **Dual-Target Explainable AI (SHAP):** All 12 SHAP visualizations computed for the top three tree ensembles across **both** target variables (`Domestic Credit By Banks Percent GDP` and `GDP Per Capita Current USD`), plus cross-model Spearman rank stability and income-regime stratification.
- **Dynamic Simulations & Animations:** Generates 3 high-resolution GIF animations covering global banking evolution (1995–2025), a macroeconomic Monte Carlo stress-test sweep (200 replications × 5 policy scenarios), and a rotating 3D partial-dependence response surface.

---

## Repository Structure

```text
GitHub_Repository/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── .gitignore
├── run_all.py                          # Single reproducible entry point
├── data/
│   ├── Global-Banking-Finance-ML-Dataset.csv      # Unmodified World Bank/IMF panel
│   └── data_dictionary_and_sources.csv            # Indicator metadata & verified reference DOIs
├── src/
│   ├── __init__.py
│   ├── config.py                       # Paths, leakage exclusions, palettes, seeds
│   ├── plot_style.py                   # 300-DPI bold serif styling & zero-overlap helpers
│   ├── data_audit.py                   # Missingness, VIF, outliers & accounting identity checks
│   ├── eda_plots.py                    # 9-taxonomy 2D/3D exploratory visualization suite
│   ├── ml_pipeline.py                  # HPO, 7 models, ablation, CV, temporal, conformal & stats
│   ├── shap_analysis.py                # 12 SHAP plot types × 3 models × 2 targets
│   ├── simulations.py                  # 3 animated GIFs + Monte Carlo stress-test tables
│   └── architecture_diagrams.py        # Graphical abstract, workflow & model diagrams
└── results/
    ├── figures/                        # main/, eda/, shap/, simulations/, diagrams/ (300 DPI)
    ├── tables/                         # CSV tables + consolidated Excel workbook
    ├── animations/                     # Anim01, Anim02, Anim03 (GIF)
    └── metrics/                        # JSON summaries (single source of truth)
```

---

## Reproducing All Results

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Execute the complete pipeline (audits, EDA, ML, SHAP, simulations, Excel workbook)
python run_all.py
```

---

## Data Source & Provenance Note

The file `data/Global-Banking-Finance-ML-Dataset.csv` is the unmodified World Bank Open Data (World Development Indicators) and IMF Financial Soundness Indicators / Financial Access Survey country-year panel (1995–2025, 192 economies, 5,518 rows, 30 columns). Because this dataset originates from international statistical agency APIs rather than literature-scraped experiments, the raw CSV contains no per-row DOI column; authoritative indicator definitions, statistical agency sources, and verified peer-reviewed literature DOIs are cataloged in `data/data_dictionary_and_sources.csv`.

---

## License & Citation

Source code is released under the [MIT License](LICENSE). Underlying World Bank Open Data indicators are distributed under CC BY 4.0. Please cite this repository using [`CITATION.cff`](CITATION.cff).

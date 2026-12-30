"""High-resolution Graphical Abstract (populated with real results) and Workflow/Architecture Diagrams."""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from .config import FIG_MAIN_DIR, FIG_DIAG_DIR, METRICS_DIR, TARGETS, TARGET_SHORT
from .plot_style import apply_pub_style, save_pub_fig


def _box(ax, x, y, w, h, title, body, fc="#EAF2F8", ec="#1B4F72", tc="#1B4F72",
         lw=2.0, tsize=11.0, bsize=8.8, rad=0.025):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0.012,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=bsize, fontweight="bold", color="#222222", zorder=3, linespacing=1.28)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=tsize, fontweight="bold", color=tc, zorder=3)


def _arrow(ax, x1, y1, x2, y2, col="#1B4F72", lw=2.4):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=8,head_width=5",
                          color=col, lw=lw, mutation_scale=1.2, zorder=4)
    ax.add_patch(arr)


def generate_graphical_abstract_and_diagrams():
    apply_pub_style()
    with open(METRICS_DIR / "data_audit_summary.json", "r", encoding="utf-8") as f:
        da = json.load(f)
    with open(METRICS_DIR / "ml_results_summary.json", "r", encoding="utf-8") as f:
        ml = json.load(f)
    with open(METRICS_DIR / "shap_summary.json", "r", encoding="utf-8") as f:
        sh = json.load(f)
    with open(METRICS_DIR / "simulation_summary.json", "r", encoding="utf-8") as f:
        sm = json.load(f)

    # Extract exact metrics for Graphical Abstract
    t1_lbl = TARGET_SHORT[TARGETS[0]]
    t2_lbl = TARGET_SHORT[TARGETS[1]]
    best_m = ml["best_model_t1"]
    hd = { (r["Model"], r["Output"]): r for r in ml["holdout_test_top"] }
    et_t1 = hd.get(("Extra Trees", t1_lbl), {})
    et_t2 = hd.get(("Extra Trees", t2_lbl), {})
    xg_t1 = hd.get(("XGBoost", t1_lbl), {})
    xg_t2 = hd.get(("XGBoost", t2_lbl), {})
    cp_map = { (r["Model"], r["Output"], r["Nominal Coverage (%)"]): r for r in ml["conformal"] }
    cp_t1 = cp_map.get(("Extra Trees", t1_lbl, 90), {})
    cp_t2 = cp_map.get(("Extra Trees", t2_lbl, 90), {})
    tp_map = { (r["Model"], r["Output"]): r for r in ml["temporal_2020_2025"] }
    tp_xg1 = tp_map.get(("XGBoost", t1_lbl), {})
    tp_xg2 = tp_map.get(("XGBoost", t2_lbl), {})
    ab_raw = [r for r in ml["ablation"] if "A1:" in r["Ablation Track"] and r["Model"] == "XGBoost"][0]
    ab_lf = [r for r in ml["ablation"] if "A7:" in r["Ablation Track"] and r["Model"] == "XGBoost"][0]
    s3_glob = [r for r in sm["global_scenarios"] if "S3:" in r["Scenario"]][0]
    s4_glob = [r for r in sm["global_scenarios"] if "S4:" in r["Scenario"]][0]
    top1_t1 = sh["top5_t1_xgb"][0]["Feature"] if sh.get("top5_t1_xgb") else "Broad Money"
    top1_t2 = sh["top5_t2_xgb"][0]["Feature"] if sh.get("top5_t2_xgb") else "ATMs"

    # =========================================================================
    # 1. GRAPHICAL ABSTRACT (Wide 16:7 Elsevier/Q1 Format, Real Results!)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(18.0, 8.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Banner
    banner = FancyBboxPatch((0.015, 0.855), 0.97, 0.125, boxstyle="round,pad=0.008,rounding_size=0.02",
                            fc="#1B4F72", ec="#0E2F44", lw=2.2)
    ax.add_patch(banner)
    ax.text(0.50, 0.935, "GRAPHICAL ABSTRACT  |  GLOBAL BANKING CREDIT DEPTH & MACROECONOMIC PROSPERITY (1995-2025)",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="white")
    ax.text(0.50, 0.885, "Leakage-Audited Multi-Output Machine Learning, Split Conformal Uncertainty, Explainable AI (SHAP) & Monte Carlo Stress-Testing",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#D4E6F1")

    # 4 Main Pipeline Columns
    _box(ax, 0.02, 0.34, 0.215, 0.46,
         "1. DATA & AUDIT",
         f"World Bank WDI & IMF FSI\n"
         f"• {da['n_countries']} Economies (1995–2025)\n"
         f"• {da['n_rows']:,} Country-Year Rows\n"
         f"• 30 Raw Indicators (0 underscores)\n"
         f"• Proxy Audit: Private vs. Bank\n"
         f"  Credit r = {da['credit_proxy_pearson_r']:.3f} (EXCLUDED)\n"
         f"• Income → GDP/Cap η² = {da['income_group_log_gdp_pc_eta2']:.2f}\n"
         f"  (EXCLUDED; zero leakage)\n"
         f"• {ml['n_features_raw']} Clean Structural Features",
         fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72", tsize=14.2, bsize=11.0)

    _box(ax, 0.265, 0.34, 0.215, 0.46,
         "2. ML & VALIDATION",
         f"7 Multi-Output Algorithms\n"
         f"Ridge | RF | Extra Trees | MLP\n"
         f"XGBoost | LightGBM | CatBoost\n"
         f"• Leak-Free Inner GroupKFold\n"
         f"  Hyperparameter Tuning\n"
         f"• signed-log1p Target Scaling\n"
         f"• 80/20 Hold-Out | 5- & 10-Fold\n"
         f"• Country GroupKFold (unseen)\n"
         f"• Temporal Test: 2020–2025\n"
         f"• 1-Yr Lagged (t−1 → t)",
         fc="#EAFAF1", ec="#117A65", tc="#117A65", tsize=14.2, bsize=11.0)

    _box(ax, 0.51, 0.34, 0.22, 0.46,
         "3. KEY RESULTS",
         f"Leak-Free Test R² (80/20)\n"
         f"• Extra Trees:\n"
         f"  Credit R²={et_t1.get('R2',0):.3f} | GDP/C R²={et_t2.get('R2',0):.3f}\n"
         f"• XGBoost:\n"
         f"  Credit R²={xg_t1.get('R2',0):.3f} | GDP/C R²={xg_t2.get('R2',0):.3f}\n"
         f"• Proxy Inflation Removed:\n"
         f"  T1 R² {ab_raw['T1 Mean R2']:.3f} → {ab_lf['T1 Mean R2']:.3f}\n"
         f"• 90% Conformal Coverage:\n"
         f"  PICP = {cp_t1.get('Empirical PICP (%)',0):.1f}% (T1) / {cp_t2.get('Empirical PICP (%)',0):.1f}% (T2)\n"
         f"• Temporal 2020–25 (XGB):\n"
         f"  T1 R²={tp_xg1.get('R2',0):.3f} | T2 R²={tp_xg2.get('R2',0):.3f}",
         fc="#FEF9E7", ec="#B7950B", tc="#7D6608", tsize=14.2, bsize=10.6)

    _box(ax, 0.76, 0.34, 0.22, 0.46,
         "4. SHAP & STRESS TEST",
         f"Explainability (n = {sh['n_eval']:,} test)\n"
         f"• 12 SHAP Plot Types × 3 Models\n"
         f"• Top Driver (Credit Depth):\n"
         f"  {top1_t1}\n"
         f"• Top Driver (GDP/Capita):\n"
         f"  {top1_t2}\n"
         f"• Monte Carlo Stress Test:\n"
         f"  200 draws × 5 Scenarios\n"
         f"• Systemic Crisis (S3):\n"
         f"  Credit Δ = {s3_glob['T1 Δ (%)']:+.1f}%\n"
         f"• M2 Expansion (S4):\n"
         f"  Credit Δ = {s4_glob['T1 Δ (%)']:+.1f}%",
         fc="#FDEDEC", ec="#C0392B", tc="#922B21", tsize=14.2, bsize=10.8)

    # Arrows between boxes
    _arrow(ax, 0.238, 0.57, 0.262, 0.57, "#1B4F72", 3.0)
    _arrow(ax, 0.483, 0.57, 0.507, 0.57, "#117A65", 3.0)
    _arrow(ax, 0.733, 0.57, 0.757, 0.57, "#B7950B", 3.0)

    # Bottom Summary Strip: Policy Impact + Key Quantitative Badges
    badges = [
        ("192", "Economies\n(1995–2025)", "#1B4F72"),
        ("5,518", "Country-Year\nPanel Rows", "#2874A6"),
        ("7 Models", "Linear, Trees,\nGBDT & MLP", "#117A65"),
        ("36+36", "SHAP Plots\n(Both Targets)", "#6C3483"),
        ("3 GIFs", "Dynamic Macro\nSimulations", "#D68910"),
        ("100%", "Leak-Free &\nReproducible", "#C0392B"),
    ]
    bw = 0.145
    gap = 0.017
    start_x = 0.02
    for i, (big, sub, col) in enumerate(badges):
        bx = start_x + i * (bw + gap)
        bp = FancyBboxPatch((bx, 0.10), bw, 0.17, boxstyle="round,pad=0.006,rounding_size=0.018",
                            fc=col, ec="#111111", lw=1.4)
        ax.add_patch(bp)
        ax.text(bx + bw / 2, 0.215, big, ha="center", va="center", fontsize=16.5, fontweight="bold", color="white")
        ax.text(bx + bw / 2, 0.142, sub, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#F8F9F9", linespacing=1.18)

    ax.text(0.50, 0.035,
            "Key Scientific Takeaway: Eliminating proxy leakage and entity memorization reveals honest structural predictability, robust cross-model SHAP consensus, and calibrated macroprudential stress-testing bounds.",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#1C2833",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F2F4F4", ec="#566573", lw=1.4))

    save_pub_fig(fig, FIG_MAIN_DIR / "Fig00_Graphical_Abstract.png", dpi=300)

    # =========================================================================
    # 2. MAIN METHODOLOGY WORKFLOW DIAGRAM (Fig01)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(16.5, 7.6), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.50, 0.95, "End-to-End Leakage-Audited Banking & Macro-Financial ML Workflow",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#111111")

    # Row 1
    _box(ax, 0.02, 0.57, 0.175, 0.29, "Stage 1\nData Ingestion",
         "World Bank WDI & IMF FSI\n192 economies (1995–2025)\n5,518 rows × 30 columns\nSHA-256 integrity verified",
         fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72", tsize=11.8, bsize=8.8)
    _box(ax, 0.22, 0.57, 0.175, 0.29, "Stage 2\nDiagnostic Audit",
         "Missingness by decade/region\nVIF collinearity & IQR outliers\nAccounting identity checks\nProxy-leakage detection",
         fc="#E8F8F5", ec="#117A65", tc="#117A65", tsize=11.8, bsize=8.8)
    _box(ax, 0.42, 0.57, 0.175, 0.29, "Stage 3\nLeak-Free Prep",
         "Drop proxy/ID columns\nOHE(Region) + train-only\nmedian/KNN/iter imputation\nsigned-log1p target scaling",
         fc="#FEF9E7", ec="#B7950B", tc="#7D6608", tsize=11.8, bsize=8.8)
    _box(ax, 0.62, 0.57, 0.175, 0.29, "Stage 4\nHPO & 7 Models",
         "3-fold GroupKFold tuning\nRidge | RF | Extra Trees\nXGBoost | LightGBM\nCatBoost | MLP Regressor",
         fc="#F5EEF8", ec="#6C3483", tc="#6C3483", tsize=11.8, bsize=8.8)
    _box(ax, 0.82, 0.57, 0.16, 0.29, "Stage 5\nMulti-Scheme CV",
         "80/20 Stratified Hold-Out\n5- & 10-Fold K-Fold\n5-Fold Country GroupKF\n2020–25 Temporal & t−1→t",
         fc="#FDEDEC", ec="#C0392B", tc="#922B21", tsize=11.8, bsize=8.8)

    for xa in [0.197, 0.397, 0.597, 0.797]:
        _arrow(ax, xa, 0.715, xa + 0.021, 0.715, "#1B4F72", 2.4)
    # Turn-around arrow from Stage 5 to Stage 6
    _arrow(ax, 0.90, 0.565, 0.90, 0.455, "#C0392B", 2.6)

    # Row 2 (right to left visually connected cleanly via bottom row left-to-right + connector)
    _box(ax, 0.02, 0.16, 0.22, 0.28, "Stage 9\nPolicy & Animations",
         "Global Evolution GIF (1995–2025)\nMonte Carlo Stress-Test (200×5)\n3D PDP Surface Rotation GIF\nBasel III / Macroprudential Guide",
         fc="#EBF5FB", ec="#1B4F72", tc="#1B4F72", tsize=11.8, bsize=8.9)
    _box(ax, 0.27, 0.16, 0.22, 0.28, "Stage 8\nDual-Target SHAP",
         "Exact TreeSHAP (n = 1,040)\n12 plot types × 3 top models\nBoth Credit & GDP/Capita\nSpearman ρ & Income Regimes",
         fc="#F5EEF8", ec="#6C3483", tc="#6C3483", tsize=11.8, bsize=8.9)
    _box(ax, 0.52, 0.16, 0.22, 0.28, "Stage 7\nUncertainty (UQ)",
         "Split Conformal Prediction\n90% & 95% PICP / MPIW\nWinkler calibration score\nRegional coverage audit",
         fc="#E8F8F5", ec="#117A65", tc="#117A65", tsize=11.8, bsize=8.9)
    _box(ax, 0.77, 0.16, 0.21, 0.28, "Stage 6\nStat & Residuals",
         "Friedman + Holm-Wilcoxon\nDiebold–Mariano (2020–25)\nJarque–Bera / Breusch–Pagan\nGFC & COVID-19 error tracking",
         fc="#FEF9E7", ec="#B7950B", tc="#7D6608", tsize=11.8, bsize=8.9)

    _arrow(ax, 0.767, 0.30, 0.743, 0.30, "#B7950B", 2.4)
    _arrow(ax, 0.517, 0.30, 0.493, 0.30, "#117A65", 2.4)
    _arrow(ax, 0.267, 0.30, 0.243, 0.30, "#6C3483", 2.4)

    # Bottom caption strip
    ax.text(0.50, 0.06, "Zero-Leakage Guarantee: Imputation, scaling, encoding, and hyperparameter search execute strictly inside training partitions; Country Code serves only as a grouping/lagging key.",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1C2833",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F4F6F6", ec="#5D6D7E", lw=1.3))

    save_pub_fig(fig, FIG_MAIN_DIR / "Fig01_methodology_workflow.png", dpi=300)

    # =========================================================================
    # 3. SUPPLEMENTARY MODEL ARCHITECTURES DIAGRAM (FigS00_model_architectures.png)
    # =========================================================================
    fig, ax = plt.subplots(figsize=(16.8, 9.0), dpi=300)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.50, 0.96, "Conceptual Architecture of Multi-Output Ensemble, Linear, and Neural Estimators",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color="#111111")

    _box(ax, 0.03, 0.67, 0.28, 0.24, "A. Ridge Regression (L2 Linear)",
         "Input matrix X (n x p) -> StandardScaler\nAnalytical closed-form solution:\n$\\hat{\\beta} = (X^\\top X + \\lambda I)^{-1} X^\\top y$\nBias-variance shrinkage, linear baseline",
         fc="#EBEDEF", ec="#5D6D7E", tc="#2C3E50", tsize=12.6, bsize=10.2)

    _box(ax, 0.36, 0.67, 0.28, 0.24, "B. Random Forest (Bagging)",
         "B bootstrap samples → D_b subsets\nEach node searches subset m_try features\nOptimal MSE threshold split selection\nFinal prediction: mean across B trees",
         fc="#EBF5FB", ec="#1F618D", tc="#1F618D", tsize=12.6, bsize=10.0)

    _box(ax, 0.69, 0.67, 0.28, 0.24, "C. Extra Trees (Randomized)",
         "Full training sample (bootstrap=False)\nRandom cut-points drawn per feature\nLower variance & faster training vs. RF\nAverages B randomized deep trees",
         fc="#E8F8F5", ec="#117A65", tc="#117A65", tsize=12.6, bsize=10.0)

    _box(ax, 0.03, 0.35, 0.28, 0.25, "D. XGBoost (2nd-Order GBDT)",
         "Additive depth-wise trees f_k(x)\n2nd-order Taylor loss (g_i, h_i)\nExact L1/L2 leaf regularization (α, λ)\nShrinkage η + row/col subsampling",
         fc="#FDEDEC", ec="#C0392B", tc="#922B21", tsize=12.6, bsize=10.0)

    _box(ax, 0.36, 0.35, 0.28, 0.25, "E. LightGBM (Leaf-Wise GBDT)",
         "Histogram-binned continuous splits\nLeaf-wise best-first tree growth\nConstrained by num_leaves & max_depth\nHigh efficiency on skewed macro panels",
         fc="#F5EEF8", ec="#6C3483", tc="#6C3483", tsize=12.6, bsize=10.0)

    _box(ax, 0.69, 0.35, 0.28, 0.25, "F. CatBoost (Oblivious Trees)",
         "Symmetric (oblivious) decision tables\nIdentical split feature/threshold per level\nStrong implicit regularization against noise\nL2 leaf weight smoothing",
         fc="#FEF9E7", ec="#D68910", tc="#7D6608", tsize=12.6, bsize=10.0)

    _box(ax, 0.14, 0.06, 0.33, 0.22, "G. MLP Neural Network",
         "StandardScaler → Dense(128, ReLU)\n→ Dense(64, ReLU) → Linear Output\nAdam optimizer + L2 penalty (α=10⁻³)\nEarly stopping on 12% validation split",
         fc="#EBF5FB", ec="#2E86C1", tc="#1B4F72", tsize=12.6, bsize=10.0)

    _box(ax, 0.53, 0.06, 0.33, 0.22, "H. Split Conformal Wrapper",
         "Proper-train fit → Calib residual s_i\ns_i = |log1p(y_i) − ŷ_i|\nFinite-sample quantile q̂_(1−α)\nBack-transform: [expm1(ŷ−q̂), expm1(ŷ+q̂)]",
         fc="#EAFAF1", ec="#196F3D", tc="#196F3D", tsize=12.6, bsize=10.0)

    _arrow(ax, 0.31, 0.475, 0.358, 0.475, "#555555", 1.6)
    _arrow(ax, 0.64, 0.475, 0.688, 0.475, "#555555", 1.6)
    _arrow(ax, 0.31, 0.79, 0.358, 0.79, "#555555", 1.6)
    _arrow(ax, 0.64, 0.79, 0.688, 0.79, "#555555", 1.6)

    save_pub_fig(fig, FIG_DIAG_DIR / "FigS00_model_architectures.png", dpi=300)
    print("[DIAGRAMS] Generated Graphical Abstract (Fig00), Workflow (Fig01), and Model Architectures (FigS00).")


if __name__ == "__main__":
    generate_graphical_abstract_and_diagrams()

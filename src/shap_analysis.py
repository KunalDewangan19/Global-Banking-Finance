"""Comprehensive SHAP Explainability Suite: Both Targets, 3 Top Models, All 12 Plot Types, Cross-Model Rank Stability."""

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import shap

from .config import (
    TARGETS, TARGET_SHORT, FIG_MAIN_DIR, FIG_SHAP_DIR,
    TABLE_DIR, METRICS_DIR, PALETTE, INC_ORD,
)
from .plot_style import apply_pub_style, bold_ticks, save_pub_fig


def _render_12_shap_plate(model_name, target_lbl, sv, base_val, X_df, out_prefix, max_eval_hm=80):
    """Render all 12 requested SHAP plots across 3 ultra-clean 2x2 plates at 300 DPI (zero overlap)."""
    exp_obj = shap.Explanation(
        values=sv,
        base_values=np.full(len(X_df), base_val),
        data=X_df.values,
        feature_names=list(X_df.columns),
    )
    mean_abs = np.abs(sv).mean(axis=0)
    order_top = np.argsort(mean_abs)[::-1]
    top_feat = X_df.columns[order_top[0]]
    second_feat = X_df.columns[order_top[1]]

    # Individual standalone high-res Bar + Beeswarm (clean, huge bold labels)
    # 1. Summary, 2. Bar, 3. Beeswarm, 4. Dot
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.2))

    # Panel (a): SHAP 1 — Summary Plot (Beeswarm style)
    plt.sca(axes[0, 0])
    shap.summary_plot(sv, X_df, max_display=10, show=False, plot_size=None, color_bar=True)
    axes[0, 0].set_title(f"(a) Summary / Beeswarm — {model_name}", fontsize=13.5, fontweight="bold")
    axes[0, 0].set_xlabel("SHAP Value (Impact on log1p Output)", fontsize=11.5, fontweight="bold")
    bold_ticks(axes[0, 0])

    # Panel (b): SHAP 2 — Bar Plot with exact Mean |SHAP|
    top10 = order_top[:10][::-1]
    t_names = [X_df.columns[i] for i in top10]
    t_vals = [mean_abs[i] for i in top10]
    bars = axes[0, 1].barh(t_names, t_vals, color=plt.cm.viridis(np.linspace(0.2, 0.9, 10)), edgecolor="#222222", lw=0.8)
    for b in bars:
        w = b.get_width()
        axes[0, 1].text(w + max(t_vals) * 0.02, b.get_y() + b.get_height() / 2,
                        f"{w:.4f}", va="center", fontsize=10.2, fontweight="bold")
    axes[0, 1].set_xlim(0, max(t_vals) * 1.24)
    axes[0, 1].set_xlabel("Mean |SHAP Value|", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_title(f"(b) Global Importance Bar — {model_name}", fontsize=13.5, fontweight="bold")
    bold_ticks(axes[0, 1])

    # Panel (c): SHAP 5 — Violin Plot
    plt.sca(axes[1, 0])
    shap.summary_plot(sv, X_df, plot_type="violin", max_display=10, show=False, plot_size=None, color_bar=True)
    axes[1, 0].set_title(f"(c) Violin Distribution — {model_name}", fontsize=13.5, fontweight="bold")
    axes[1, 0].set_xlabel("SHAP Value (log1p Scale)", fontsize=11.5, fontweight="bold")
    bold_ticks(axes[1, 0])

    # Panel (d): SHAP 12 — Layered Violin Plot
    plt.sca(axes[1, 1])
    shap.summary_plot(sv, X_df, plot_type="layered_violin", max_display=8, show=False, plot_size=None, color_bar=True)
    axes[1, 1].set_title(f"(d) Layered Violin — {model_name}", fontsize=13.5, fontweight="bold")
    axes[1, 1].set_xlabel("SHAP Value (log1p Scale)", fontsize=11.5, fontweight="bold")
    bold_ticks(axes[1, 1])

    fig.suptitle(f"{model_name} SHAP Global Attribution Suite (1/3) — {target_lbl}", fontsize=16.5, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_SHAP_DIR / f"{out_prefix}_plate1_global.png", tight_rect=[0, 0, 1, 0.96])

    # Plate 2: Dependence + Scatter (Top 2 Features) + Dot Plot (separate clean panel!)
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.4))

    shap.dependence_plot(top_feat, sv, X_df, interaction_index=second_feat, ax=axes[0, 0], show=False)
    axes[0, 0].set_title(f"(a) Dependence: {top_feat} × {second_feat}", fontsize=13.0, fontweight="bold")
    bold_ticks(axes[0, 0])

    shap.dependence_plot(second_feat, sv, X_df, interaction_index=top_feat, ax=axes[0, 1], show=False)
    axes[0, 1].set_title(f"(b) Dependence: {second_feat} × {top_feat}", fontsize=13.0, fontweight="bold")
    bold_ticks(axes[0, 1])

    # Panel (c): Scatter (SHAP vs Feature Value colored by SHAP magnitude)
    f_vals = X_df[top_feat].values
    s_vals = sv[:, order_top[0]]
    sc = axes[1, 0].scatter(f_vals, s_vals, c=X_df[second_feat].values, cmap="coolwarm", s=22, alpha=0.72, edgecolors="none")
    fig.colorbar(sc, ax=axes[1, 0], label=second_feat)
    axes[1, 0].axhline(0, color="#111111", ls="--", lw=1.6)
    axes[1, 0].set_xlabel(top_feat, fontweight="bold")
    axes[1, 0].set_ylabel(f"SHAP({top_feat})", fontweight="bold")
    axes[1, 0].set_title(f"(c) Feature-SHAP Scatter: {top_feat}", fontsize=13.0, fontweight="bold")
    bold_ticks(axes[1, 0])

    # Panel (d): Top-10 Dot Plot (Mean + IQR horizontal)
    for rank_i, fi in enumerate(order_top[:10][::-1]):
        vals_f = sv[:, fi]
        q25, q50, q75 = np.percentile(vals_f, [25, 50, 75])
        axes[1, 1].plot([q25, q75], [rank_i, rank_i], color="#1B4F72", lw=4.5, solid_capstyle="round")
        axes[1, 1].scatter(q50, rank_i, color="#C0392B", s=95, zorder=4, edgecolors="#111111", lw=0.8)
    axes[1, 1].axvline(0, color="#111111", ls="--", lw=1.6)
    axes[1, 1].set_yticks(range(10)); axes[1, 1].set_yticklabels(t_names)
    axes[1, 1].set_xlabel("SHAP Value Median & IQR (log1p Scale)", fontweight="bold")
    axes[1, 1].set_title(f"(d) Dot/Interval Attribution — {model_name}", fontsize=13.0, fontweight="bold")
    bold_ticks(axes[1, 1])

    fig.suptitle(f"{model_name} SHAP Dependence & Interaction Suite (2/3) — {target_lbl}", fontsize=16.5, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_SHAP_DIR / f"{out_prefix}_plate2_dependence.png", tight_rect=[0, 0, 1, 0.96])

    # Plate 3: Individual Standalone Waterfall, Decision, Heatmap & Force Plot (huge crisp text!)
    fig_wf = plt.figure(figsize=(11.5, 6.8))
    shap.plots.waterfall(exp_obj[0], max_display=10, show=False)
    fig_wf.suptitle(f"{model_name} — SHAP Waterfall (Test Obs #0, {target_lbl})", fontsize=14.5, fontweight="bold", y=1.01)
    save_pub_fig(fig_wf, FIG_SHAP_DIR / f"{out_prefix}_waterfall.png")

    fig_dc = plt.figure(figsize=(11.5, 6.8))
    shap.decision_plot(base_val, sv[:30], X_df.iloc[:30], feature_display_range=slice(None, -11, -1), show=False)
    fig_dc.suptitle(f"{model_name} — SHAP Decision Plot (30 Test Obs, {target_lbl})", fontsize=14.5, fontweight="bold", y=1.01)
    save_pub_fig(fig_dc, FIG_SHAP_DIR / f"{out_prefix}_decision.png")

    fig_hm = plt.figure(figsize=(11.8, 6.8))
    shap.plots.heatmap(exp_obj[:min(max_eval_hm, len(exp_obj))], max_display=10, show=False)
    fig_hm.suptitle(f"{model_name} — SHAP Heatmap ({min(max_eval_hm, len(exp_obj))} Test Obs, {target_lbl})", fontsize=14.5, fontweight="bold", y=1.01)
    save_pub_fig(fig_hm, FIG_SHAP_DIR / f"{out_prefix}_heatmap.png")

    # Force Plot (Matplotlib static, rounded clean values)
    X_force = X_df.iloc[0].round(2)
    shap.force_plot(base_val, sv[0], X_force, matplotlib=True, show=False, figsize=(15.5, 3.9))
    fig_fc = plt.gcf()
    fig_fc.suptitle(f"{model_name} — SHAP Force Plot (Test Obs #0, {target_lbl})", fontsize=14.0, fontweight="bold", y=1.06)
    save_pub_fig(fig_fc, FIG_SHAP_DIR / f"{out_prefix}_force.png")

    return mean_abs


def run_shap_analysis(ctx):
    apply_pub_style()
    df_ml = ctx["df_ml"]
    idx_te = ctx["idx_te"]
    X_te_t = ctx["X_te_t"]
    feat_names = ctx["feat_names_out"]
    fitted_models = ctx["fitted_models"]

    # Use up to 1,000 test observations (full test set if <= 1,050!)
    n_eval = min(len(idx_te), 1040)
    X_eval = pd.DataFrame(X_te_t[:n_eval], columns=feat_names)
    income_eval = df_ml.iloc[idx_te[:n_eval]]["Income Group"].values

    shap_models = ["XGBoost", "LightGBM", "Extra Trees"]
    importance_store = {0: {}, 1: {}}
    sv_store = {0: {}, 1: {}}
    base_store = {0: {}, 1: {}}
    rank_rows = []

    for oi in (0, 1):
        t_lbl = TARGET_SHORT[TARGETS[oi]]
        t_tag = "T1_BankCredit" if oi == 0 else "T2_GDPPerCapita"
        for m_name in shap_models:
            print(f"[SHAP] Computing exact TreeSHAP for {m_name} | {t_lbl} (n={n_eval})...")
            mdl = fitted_models[m_name][oi]
            explainer = shap.TreeExplainer(mdl)
            sv = explainer.shap_values(X_eval)
            if isinstance(sv, list):
                sv = sv[0]
            sv = np.asarray(sv, dtype=float)
            bv = explainer.expected_value
            bv = float(np.ravel(bv)[0]) if isinstance(bv, (list, np.ndarray)) else float(bv)

            sv_store[oi][m_name] = sv
            base_store[oi][m_name] = bv
            mean_abs = _render_12_shap_plate(
                m_name, t_lbl, sv, bv, X_eval,
                out_prefix=f"{m_name.replace(' ', '_')}_{t_tag}",
            )
            importance_store[oi][m_name] = mean_abs
            ord_i = np.argsort(mean_abs)[::-1]
            for rk, fi in enumerate(ord_i, 1):
                rank_rows.append({
                    "Output": t_lbl, "Model": m_name, "Rank": rk,
                    "Feature": feat_names[fi], "Mean |SHAP|": round(float(mean_abs[fi]), 5),
                })

    rank_df = pd.DataFrame(rank_rows)
    rank_df.to_csv(TABLE_DIR / "T09_shap_feature_rankings_both_targets.csv", index=False)

    # Cross-Model SHAP Rank Stability (Spearman rho)
    corr_rows = []
    for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
        for i, m1 in enumerate(shap_models):
            for j, m2 in enumerate(shap_models):
                if j > i:
                    rho, pv = spearmanr(importance_store[oi][m1], importance_store[oi][m2])
                    corr_rows.append({
                        "Output": t_lbl, "Model Pair": f"{m1} vs. {m2}",
                        "Spearman rho": round(float(rho), 4), "p-value": float(pv),
                    })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(TABLE_DIR / "TS11_shap_cross_model_rank_correlation.csv", index=False)

    # Income-Group Stratified Mean |SHAP| (for Extra Trees, both targets)
    strat_rows = []
    for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
        sv_et = sv_store[oi]["Extra Trees"]
        top5_i = np.argsort(np.abs(sv_et).mean(0))[::-1][:6]
        for inc in INC_ORD:
            mk = income_eval == inc
            if mk.sum() >= 5:
                row = {"Output": t_lbl, "Income Group": inc, "N": int(mk.sum())}
                for fi in top5_i:
                    row[feat_names[fi]] = round(float(np.abs(sv_et[mk, fi]).mean()), 4)
                strat_rows.append(row)
    pd.DataFrame(strat_rows).to_csv(TABLE_DIR / "TS12_shap_stratified_by_income.csv", index=False)

    # MAIN MANUSCRIPT FIGURE 9: Dual-Target SHAP Summary & Cross-Model Consensus
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.0))
    for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
        sv_xgb = sv_store[oi]["XGBoost"]
        # Top row: Beeswarm (XGBoost)
        plt.sca(axes[0, oi])
        shap.summary_plot(sv_xgb, X_eval, max_display=10, show=False, plot_size=None, color_bar=True)
        axes[0, oi].set_title(f"({'ab'[oi]}) XGBoost SHAP Beeswarm — {t_lbl}", fontsize=13.8, fontweight="bold")
        axes[0, oi].set_xlabel("SHAP Value (Impact on log1p Output)", fontsize=11.8, fontweight="bold")
        bold_ticks(axes[0, oi])

        # Bottom row: Normalized 3-Model Global Importance Comparison (Top 8 features by avg rank)
        norm_imp = {}
        for m_name in shap_models:
            v = importance_store[oi][m_name]
            norm_imp[m_name] = v / (v.sum() + 1e-12) * 100.0
        avg_share = np.mean([norm_imp[m] for m in shap_models], axis=0)
        top8 = np.argsort(avg_share)[::-1][:8][::-1]
        y_p = np.arange(8); bh = 0.26
        m_cols = ["#C0392B", "#6C3483", "#117A65"]
        for mi, (m_name, mc) in enumerate(zip(shap_models, m_cols)):
            vals = norm_imp[m_name][top8]
            axes[1, oi].barh(y_p + (mi - 1) * bh, vals, height=bh, color=mc, edgecolor="#222222", lw=0.5, label=m_name)
        axes[1, oi].set_yticks(y_p)
        axes[1, oi].set_yticklabels([feat_names[k] for k in top8])
        axes[1, oi].set_xlabel("Relative Mean |SHAP| Share (%)", fontsize=11.8, fontweight="bold")
        rho_pair = corr_df[(corr_df["Output"] == t_lbl)]["Spearman rho"].mean()
        axes[1, oi].set_title(f"({'cd'[oi]}) 3-Model SHAP Share Consensus (Mean ρ={rho_pair:.3f})", fontsize=13.4, fontweight="bold")
        axes[1, oi].legend(loc="lower right", frameon=True, facecolor="white", fontsize=10.5)
        bold_ticks(axes[1, oi])

    fig.suptitle("Dual-Target Explainable AI (SHAP): Directional Attribution and Cross-Model Consensus",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig09_shap_dual_target_consensus.png", tight_rect=[0, 0, 1, 0.96])

    # MAIN MANUSCRIPT FIGURE 10: Dependence Interactions + Income-Stratified SHAP
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 11.2))
    for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
        sv_xgb = sv_store[oi]["XGBoost"]
        ma = importance_store[oi]["XGBoost"]
        ord_i = np.argsort(ma)[::-1]
        f1, f2 = feat_names[ord_i[0]], feat_names[ord_i[1]]
        shap.dependence_plot(f1, sv_xgb, X_eval, interaction_index=f2, ax=axes[0, oi], show=False)
        axes[0, oi].set_title(f"({'ab'[oi]}) {t_lbl}: {f1} × {f2}", fontsize=13.2, fontweight="bold")
        bold_ticks(axes[0, oi])

        # Bottom: Income-group stratified Mean |SHAP| for top 5 features
        top5 = ord_i[:5]
        x_f = np.arange(5); w_f = 0.19
        for gi, inc in enumerate(INC_ORD):
            mk = income_eval == inc
            if mk.sum() > 0:
                vals = np.abs(sv_xgb[mk][:, top5]).mean(axis=0)
                axes[1, oi].bar(x_f + (gi - 1.5) * w_f, vals, width=w_f, color=PALETTE[gi],
                                edgecolor="#222222", lw=0.5, label=inc)
        axes[1, oi].set_xticks(x_f)
        axes[1, oi].set_xticklabels([feat_names[k] for k in top5], fontsize=9.8)
        axes[1, oi].set_ylabel("Mean |SHAP| (log1p Scale)", fontweight="bold")
        axes[1, oi].set_title(f"({'cd'[oi]}) Income-Stratified Driver Strength — {t_lbl}", fontsize=13.2, fontweight="bold")
        axes[1, oi].legend(loc="upper right", ncol=2, fontsize=9.8, frameon=True, facecolor="white")
        bold_ticks(axes[1, oi], x_rot=18, x_ha="right")

    fig.suptitle("Nonlinear SHAP Feature Interactions and Income-Regime Heterogeneity",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig10_shap_interactions_and_regimes.png", tight_rect=[0, 0, 1, 0.96])

    shap_meta = {
        "n_eval": int(n_eval),
        "top5_t1_xgb": rank_df[(rank_df["Output"] == TARGET_SHORT[TARGETS[0]]) & (rank_df["Model"] == "XGBoost")].head(5).to_dict(orient="records"),
        "top5_t2_xgb": rank_df[(rank_df["Output"] == TARGET_SHORT[TARGETS[1]]) & (rank_df["Model"] == "XGBoost")].head(5).to_dict(orient="records"),
        "cross_model_spearman": corr_df.to_dict(orient="records"),
    }
    with open(METRICS_DIR / "shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(shap_meta, f, indent=2)

    print("[SHAP] Completed all 12 plot types × 3 models × 2 targets + consensus plates!")
    return shap_meta

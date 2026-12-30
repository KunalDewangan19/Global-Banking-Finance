"""Comprehensive dataset, missingness, outlier, collinearity, and identity audit."""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import (
    DATA_CSV, FIG_MAIN_DIR, FIG_EDA_DIR, TABLE_DIR, METRICS_DIR,
    REGION_MAP, INCOME_SHORT_MAP, INC_ORD, DEC_ORD, FEAT_SHORT, TARGETS, PALETTE,
)
from .plot_style import apply_pub_style, bold_ticks, save_pub_fig


def load_enriched_dataframe():
    """Load unmodified original CSV and add visualization-only stratification labels."""
    raw = pd.read_csv(DATA_CSV)
    df = raw.copy()
    df["Region Short"] = df["Region"].map(lambda x: REGION_MAP.get(x, str(x)))
    df["Income Group"] = df["Income Level"].map(lambda x: INCOME_SHORT_MAP.get(x, str(x)))
    df["Decade"] = pd.cut(
        df["Year"], bins=[1994, 2004, 2014, 2025],
        labels=["1995-2004", "2005-2014", "2015-2025"],
    ).astype(str)
    df["Credit Tier"] = pd.qcut(
        df["Domestic Credit By Banks Percent GDP"].rank(method="first"),
        q=3, labels=["Low Credit", "Medium Credit", "High Credit"],
    ).astype(str)
    df.loc[df["Domestic Credit By Banks Percent GDP"].isna(), "Credit Tier"] = "Unreported"
    return raw, df


def run_data_audit():
    """Generate full descriptive, missingness, outlier, VIF, and accounting identity audits."""
    apply_pub_style()
    raw, df = load_enriched_dataframe()
    num_cols = [c for c in raw.columns if c not in ["Country Name", "Country Code", "Region", "Income Level", "Year"]]

    # 1. Descriptive Statistics Table
    desc_rows = []
    for c in ["Year"] + num_cols:
        s = raw[c].dropna()
        q01, q05, q25, q50, q75, q95, q99 = np.percentile(s, [1, 5, 25, 50, 75, 95, 99])
        iqr = q75 - q25
        n_out = int(((s < q25 - 1.5 * iqr) | (s > q75 + 1.5 * iqr)).sum())
        n_ext = int(((s < q25 - 3.0 * iqr) | (s > q75 + 3.0 * iqr)).sum())
        desc_rows.append({
            "Indicator": FEAT_SHORT.get(c, c),
            "Original Column": c,
            "Count": int(len(s)),
            "Missing (%)": round(100.0 * raw[c].isna().mean(), 2),
            "Mean": float(s.mean()),
            "SD": float(s.std()),
            "Skewness": float(s.skew()),
            "Kurtosis": float(s.kurtosis()),
            "Min": float(s.min()),
            "P01": float(q01),
            "Q1": float(q25),
            "Median": float(q50),
            "Q3": float(q75),
            "P99": float(q99),
            "Max": float(s.max()),
            "IQR Outliers (1.5x)": n_out,
            "Extreme Outliers (3.0x)": n_ext,
        })
    desc_df = pd.DataFrame(desc_rows)
    desc_df.to_csv(TABLE_DIR / "T01_descriptive_statistics_and_outliers.csv", index=False)

    # 2. Decade & Regional Missingness Table
    miss_dec = (
        df.groupby("Decade")[num_cols]
        .apply(lambda g: g.isna().mean() * 100.0)
        .reindex(DEC_ORD)
        .T
    )
    miss_dec.index = [FEAT_SHORT.get(c, c) for c in miss_dec.index]
    miss_dec["Overall (%)"] = [raw[c].isna().mean() * 100.0 for c in num_cols]
    miss_dec = miss_dec.round(2)
    miss_dec.to_csv(TABLE_DIR / "TS01_missingness_by_decade.csv")

    miss_reg = (
        df.groupby("Region Short")[num_cols]
        .apply(lambda g: g.isna().mean() * 100.0)
        .T
    )
    miss_reg.index = [FEAT_SHORT.get(c, c) for c in miss_reg.index]
    miss_reg.round(2).to_csv(TABLE_DIR / "TS02_missingness_by_region.csv")

    # 3. Proxy & Accounting Identity Audit
    sp = raw[["Lending Interest Rate Percent", "Deposit Interest Rate Percent", "Interest Rate Spread Percent"]].dropna()
    spread_err = (sp["Lending Interest Rate Percent"] - sp["Deposit Interest Rate Percent"] - sp["Interest Rate Spread Percent"]).abs()

    cr_pair = raw[["Domestic Credit By Banks Percent GDP", "Domestic Credit Private Sector Percent GDP"]].dropna()
    r_cr, p_cr = stats.pearsonr(cr_pair.iloc[:, 0], cr_pair.iloc[:, 1])
    cr_diff = (cr_pair.iloc[:, 1] - cr_pair.iloc[:, 0]).abs()

    gdp_pair = raw[["GDP Per Capita Current USD", "GDP Current USD"]].dropna()
    r_gdp, _ = stats.pearsonr(np.log1p(gdp_pair.iloc[:, 0]), np.log1p(gdp_pair.iloc[:, 1]))

    # Income Level vs GDP Per Capita association (ANOVA / Eta^2)
    inc_df = df[["Income Group", "GDP Per Capita Current USD"]].dropna()
    inc_df = inc_df[inc_df["Income Group"].isin(INC_ORD)]
    groups_gdp = [np.log1p(g["GDP Per Capita Current USD"].values) for _, g in inc_df.groupby("Income Group")]
    f_inc, p_inc = stats.f_oneway(*groups_gdp)
    grand_m = np.log1p(inc_df["GDP Per Capita Current USD"]).mean()
    ss_between = sum(len(g) * (np.mean(g) - grand_m) ** 2 for g in groups_gdp)
    ss_total = np.sum((np.log1p(inc_df["GDP Per Capita Current USD"].values) - grand_m) ** 2)
    eta2_inc = ss_between / ss_total

    # 4. Multicollinearity (VIF) for Structural Predictors (excluding targets & leaky proxies)
    struct_cols = [
        c for c in num_cols
        if c not in TARGETS + [
            "Domestic Credit Private Sector Percent GDP",
            "Domestic Credit Financial Sector Percent GDP",
            "GDP Current USD",
        ]
    ]
    X_vif = raw[struct_cols].copy()
    X_vif = X_vif.fillna(X_vif.median())
    X_vif_std = (X_vif - X_vif.mean()) / (X_vif.std() + 1e-12)
    vif_rows = []
    for i, c in enumerate(struct_cols):
        v = float(variance_inflation_factor(X_vif_std.values, i))
        vif_rows.append({"Feature": FEAT_SHORT.get(c, c), "Original Column": c, "VIF": round(v, 2)})
    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    vif_df.to_csv(TABLE_DIR / "TS03_multicollinearity_vif_audit.csv", index=False)

    # 5. Extreme Values & Documented WDI Redenomination/Unit Anomaly Audit
    anom_mask = (
        (raw["Domestic Credit By Banks Percent GDP"] > 350)
        | (raw["Broad Money Percent GDP"] > 500)
        | (raw["Bank Capital To Assets Percent"] > 100)
    )
    anom_df = raw.loc[anom_mask, [
        "Country Name", "Country Code", "Region", "Year",
        "Domestic Credit By Banks Percent GDP",
        "Broad Money Percent GDP",
        "Bank Capital To Assets Percent",
        "Bank Nonperforming Loans Percent",
        "Inflation Consumer Prices Percent",
    ]].sort_values(["Country Name", "Year"])
    anom_df.to_csv(TABLE_DIR / "TS04_extreme_bank_credit_records.csv", index=False)

    # 6. Panel Structure Summary
    yr_per_country = raw.groupby("Country Code")["Year"].count()
    audit_summary = {
        "n_rows": int(raw.shape[0]),
        "n_cols": int(raw.shape[1]),
        "n_countries": int(raw["Country Code"].nunique()),
        "year_min": int(raw["Year"].min()),
        "year_max": int(raw["Year"].max()),
        "n_years": int(raw["Year"].nunique()),
        "duplicate_country_year": int(raw.duplicated(["Country Code", "Year"]).sum()),
        "obs_per_country_min": int(yr_per_country.min()),
        "obs_per_country_median": float(yr_per_country.median()),
        "obs_per_country_max": int(yr_per_country.max()),
        "countries_full_31_years": int((yr_per_country == 31).sum()),
        "n_complete_targets": int(raw.dropna(subset=TARGETS).shape[0]),
        "n_wdi_redenom_rows": int(((raw["Domestic Credit By Banks Percent GDP"] > 350) | (raw["Broad Money Percent GDP"] > 500)).sum()),
        "n_jordan_cap_anomaly": int((raw["Bank Capital To Assets Percent"] > 100).sum()),
        "n_regions": int(raw["Region"].nunique()),
        "n_income_levels": int(raw["Income Level"].nunique()),
        "underscore_cols": int(sum("_" in c for c in raw.columns)),
        "doi_cols_in_raw_csv": int(sum("doi" in c.lower() for c in raw.columns)),
        "credit_proxy_pearson_r": float(r_cr),
        "credit_proxy_median_abs_diff": float(cr_diff.median()),
        "credit_proxy_n": int(len(cr_pair)),
        "spread_identity_max_err": float(spread_err.max()),
        "spread_identity_mean_err": float(spread_err.mean()),
        "spread_identity_n": int(len(sp)),
        "log_gdp_total_vs_percap_r": float(r_gdp),
        "income_group_log_gdp_pc_eta2": float(eta2_inc),
        "income_group_anova_f": float(f_inc),
        "regions_counts": df["Region Short"].value_counts().to_dict(),
        "income_counts": df["Income Group"].value_counts().to_dict(),
    }
    with open(METRICS_DIR / "data_audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    # 7. High-Resolution Missingness & Data-Coverage Audit Figure (Main + Supp)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 8.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Horizontal bar of completeness %
    comp = (100.0 - desc_df.set_index("Indicator")["Missing (%)"]).drop("Year", errors="ignore").sort_values()
    bar_cols = ["#C0392B" if v < 50 else ("#D68910" if v < 80 else "#117A65") for v in comp.values]
    bars = axes[0].barh(comp.index, comp.values, color=bar_cols, edgecolor="#222222", linewidth=0.7)
    for b in bars:
        w = b.get_width()
        axes[0].text(w + 1.2, b.get_y() + b.get_height() / 2, f"{w:.1f}%",
                     va="center", ha="left", fontsize=9.8, fontweight="bold")
    axes[0].axvline(50, color="#C0392B", linestyle="--", linewidth=1.4, label="50% Threshold")
    axes[0].axvline(80, color="#117A65", linestyle="--", linewidth=1.4, label="80% Threshold")
    axes[0].set_xlim(0, 114)
    axes[0].set_xlabel("Observed Data Completeness (%)", fontweight="bold")
    axes[0].set_title("(a) Overall Indicator Completeness (N = 5,518)", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", fontsize=10.5)
    bold_ticks(axes[0])

    # Right: Decade-wise missingness heatmap
    hm_data = miss_dec[DEC_ORD].copy()
    hm_data = hm_data.loc[comp.index[::-1]]
    sns.heatmap(
        hm_data, annot=True, fmt=".1f", cmap="YlOrRd", vmin=0, vmax=100,
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Missing Values (%)", "shrink": 0.78},
        annot_kws={"size": 9.2, "weight": "bold"}, ax=axes[1],
    )
    axes[1].set_title("(b) Missingness Rate by Decade (%)", fontweight="bold")
    axes[1].set_xlabel("Observation Period", fontweight="bold")
    axes[1].set_ylabel("")
    bold_ticks(axes[1], x_rot=0, y_rot=0)

    fig.suptitle("Global Banking & Finance Panel Data Coverage and Missingness Audit (1995-2025)",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig02_missingness_audit.png", tight_rect=[0, 0, 1, 0.96])

    # 8. Regional Data Profile & VIF Bar Chart (Supplementary)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    vif_plot = vif_df.sort_values("VIF")
    vcols = ["#C0392B" if v >= 10 else ("#D68910" if v >= 5 else "#1B4F72") for v in vif_plot["VIF"]]
    vb = axes[0].barh(vif_plot["Feature"], vif_plot["VIF"], color=vcols, edgecolor="#222222", linewidth=0.7)
    for b in vb:
        w = b.get_width()
        axes[0].text(w + max(vif_plot["VIF"]) * 0.015, b.get_y() + b.get_height() / 2,
                     f"{w:.1f}", va="center", fontsize=9.8, fontweight="bold")
    axes[0].axvline(10, color="#C0392B", linestyle="--", linewidth=1.6, label="VIF = 10")
    axes[0].axvline(5, color="#D68910", linestyle=":", linewidth=1.6, label="VIF = 5")
    axes[0].set_xlim(0, max(vif_plot["VIF"]) * 1.18)
    axes[0].set_xlabel("Variance Inflation Factor (VIF)", fontweight="bold")
    axes[0].set_title("(a) Multicollinearity Diagnostic (Structural Predictors)", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True, facecolor="white")
    bold_ticks(axes[0])

    # Right: Country count by Region & Income Group stacked
    ct_ri = pd.crosstab(df.drop_duplicates("Country Code")["Region Short"],
                        df.drop_duplicates("Country Code")["Income Group"]).reindex(columns=INC_ORD, fill_value=0)
    ct_ri = ct_ri.loc[ct_ri.sum(axis=1).sort_values().index]
    left = np.zeros(len(ct_ri))
    for i, grp in enumerate(INC_ORD):
        vals = ct_ri[grp].values
        axes[1].barh(ct_ri.index, vals, left=left, color=PALETTE[i], edgecolor="white", linewidth=0.9, label=grp)
        for k, v in enumerate(vals):
            if v >= 4:
                axes[1].text(left[k] + v / 2, k, str(int(v)), ha="center", va="center",
                             color="white", fontsize=10, fontweight="bold")
        left += vals
    for k, tot in enumerate(left):
        axes[1].text(tot + 0.8, k, f"n={int(tot)}", va="center", fontsize=10.5, fontweight="bold")
    axes[1].set_xlim(0, left.max() * 1.18)
    axes[1].set_xlabel("Number of Economies", fontweight="bold")
    axes[1].set_title("(b) Unique Economies by Region & Income Group (N = 192)", fontweight="bold")
    axes[1].legend(title="Income Group", loc="lower right", frameon=True, facecolor="white")
    bold_ticks(axes[1])

    fig.suptitle("Structural Predictor Collinearity (VIF) and Geographic Sample Composition",
                 fontsize=16.5, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS01_vif_and_sample_composition.png", tight_rect=[0, 0, 1, 0.95])

    print("[DATA AUDIT] Completed:", json.dumps({
        "rows": audit_summary["n_rows"],
        "countries": audit_summary["n_countries"],
        "complete_targets": audit_summary["n_complete_targets"],
        "credit_proxy_r": round(audit_summary["credit_proxy_pearson_r"], 4),
        "spread_max_err": round(audit_summary["spread_identity_max_err"], 6),
        "income_eta2": round(audit_summary["income_group_log_gdp_pc_eta2"], 4),
    }))
    return audit_summary


if __name__ == "__main__":
    run_data_audit()

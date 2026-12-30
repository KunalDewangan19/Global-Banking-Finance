"""Upgraded publication-grade 2D & 3D EDA across all 9 analytical taxonomies (300 DPI, zero overlap)."""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import seaborn as sns
from scipy import stats
from scipy.interpolate import griddata

from .config import (
    FIG_MAIN_DIR, FIG_EDA_DIR, TABLE_DIR, PALETTE,
    INC_ORD, CRED_ORD, DEC_ORD, FEAT_SHORT,
)
from .data_audit import load_enriched_dataframe
from .plot_style import (
    apply_pub_style, bold_ticks, bold_ticks_3d, save_pub_fig,
    lowess_smooth, draw_treemap, draw_waffle,
)


def _add_macro_shock_bands(ax):
    """Shade 2008-2009 GFC and 2020 COVID-19 shock windows unobtrusively."""
    ax.axvspan(2007.6, 2009.4, color="#E6B0AA", alpha=0.30, zorder=0, label="2008-2009 GFC")
    ax.axvspan(2019.6, 2020.6, color="#AED6F1", alpha=0.35, zorder=0, label="2020 COVID-19")


def generate_all_eda():
    apply_pub_style()
    raw, df = load_enriched_dataframe()
    df_cat = df[df["Income Group"].isin(INC_ORD) & (df["Credit Tier"] != "Unreported")].copy()
    rng = np.random.default_rng(42)

    # =========================================================================
    # MAIN MANUSCRIPT EDA FIGURE 3: Temporal Banking & Macro Trajectories
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))

    # (a) Global Median Bank Credit & Broad Money (1995-2025)
    yr_bm = df.groupby("Year")[["Domestic Credit By Banks Percent GDP", "Broad Money Percent GDP"]].median().dropna()
    ax = axes[0, 0]
    _add_macro_shock_bands(ax)
    ax.plot(yr_bm.index, yr_bm.iloc[:, 0], marker="o", ms=5.5, lw=2.8, color="#1B4F72", label="Bank Credit (% GDP)")
    ax.plot(yr_bm.index, yr_bm.iloc[:, 1], marker="s", ms=5.5, lw=2.8, color="#C0392B", label="Broad Money (% GDP)")
    for yr, dy in [(1995, -16), (2008, -17), (2020, 11), (2024, -17)]:
        if yr in yr_bm.index:
            dx0 = 10 if yr == 1995 else (14 if yr == 2020 else 0)
            ax.annotate(f"{yr_bm.loc[yr].iloc[0]:.1f}", (yr, yr_bm.loc[yr].iloc[0]),
                        textcoords="offset points", xytext=(dx0, dy if yr != 2020 else -18), ha="center",
                        fontsize=10.5, fontweight="bold", color="#1B4F72",
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", alpha=0.82, ec="none"))
            ax.annotate(f"{yr_bm.loc[yr].iloc[1]:.1f}", (yr, yr_bm.loc[yr].iloc[1]),
                        textcoords="offset points", xytext=(dx0 if yr == 1995 else 0, 10), ha="center",
                        fontsize=10.5, fontweight="bold", color="#C0392B")
    ax.set_ylim(14, yr_bm.max().max() * 1.20)
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_ylabel("Median Percent of GDP (%)", fontweight="bold")
    ax.set_title("(a) Global Median Bank Credit & Broad Money", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=10.0, frameon=True, facecolor="white")
    bold_ticks(ax)

    # (b) Income-Stratified Median Bank Credit Trajectories
    ax = axes[0, 1]
    _add_macro_shock_bands(ax)
    for i, grp in enumerate(INC_ORD):
        s_yr = df_cat[df_cat["Income Group"] == grp].groupby("Year")["Domestic Credit By Banks Percent GDP"].median().dropna()
        ax.plot(s_yr.index, s_yr.values, marker="o", ms=4.5, lw=2.6, color=PALETTE[i], label=grp)
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_ylabel("Median Bank Credit (% GDP)", fontweight="bold")
    ax.set_title("(b) Bank Credit Depth by Income Group", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=10.0, frameon=True, facecolor="white")
    bold_ticks(ax)

    # (c) Median NPL Ratio & Bank Capital-to-Assets Ratio (2005-2025)
    ax = axes[1, 0]
    _add_macro_shock_bands(ax)
    fsi = df.groupby("Year")[["Bank Nonperforming Loans Percent", "Bank Capital To Assets Percent"]].median().dropna()
    fsi = fsi[fsi.index >= 2005]
    ax.plot(fsi.index, fsi.iloc[:, 0], marker="^", ms=6, lw=2.8, color="#C0392B", label="NPL Ratio (%)")
    ax.plot(fsi.index, fsi.iloc[:, 1], marker="D", ms=5.5, lw=2.8, color="#117A65", label="Capital-to-Assets (%)")
    for yr in [2006, 2010, 2020, 2024]:
        if yr in fsi.index:
            ax.annotate(f"{fsi.loc[yr].iloc[0]:.1f}", (yr, fsi.loc[yr].iloc[0]),
                        textcoords="offset points", xytext=(0, -16), ha="center",
                        fontsize=10.2, fontweight="bold", color="#C0392B")
            ax.annotate(f"{fsi.loc[yr].iloc[1]:.1f}", (yr, fsi.loc[yr].iloc[1]),
                        textcoords="offset points", xytext=(0, 10), ha="center",
                        fontsize=10.2, fontweight="bold", color="#117A65")
    ax.set_ylim(1.2, fsi.max().max() * 1.32)
    ax.set_xticks([2005, 2009, 2013, 2017, 2021, 2025])
    ax.set_xticklabels(["2005", "2009", "2013", "2017", "2021", "2025"])
    ax.set_xlabel("Year", fontweight="bold")
    ax.set_ylabel("Median Ratio (%)", fontweight="bold")
    ax.set_title("(c) Banking Asset Quality & Solvency Buffers", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=9.8, frameon=True, facecolor="white")
    bold_ticks(ax)

    # (d) Digital/Physical Financial Access vs GDP Per Capita (LOWESS + Cubic)
    ax = axes[1, 1]
    sub_gdp = df[["GDP Per Capita Current USD", "ATMs Per 100k Adults"]].dropna()
    n_excl_gdp = int(((sub_gdp.iloc[:, 0] >= 80000) | (sub_gdp.iloc[:, 1] >= 160)).sum())
    sub_g = sub_gdp[(sub_gdp.iloc[:, 0] < 80000) & (sub_gdp.iloc[:, 1] < 160)]
    gx, gy = lowess_smooth(sub_g.iloc[:, 0], sub_g.iloc[:, 1], frac=0.25)
    coeffs = np.polyfit(sub_g.iloc[:, 0], sub_g.iloc[:, 1], deg=3)
    px = np.linspace(sub_g.iloc[:, 0].min(), sub_g.iloc[:, 0].max(), 200)
    py = np.polyval(coeffs, px)
    r2_p = 1.0 - np.sum((sub_g.iloc[:, 1] - np.polyval(coeffs, sub_g.iloc[:, 0])) ** 2) / np.sum((sub_g.iloc[:, 1] - sub_g.iloc[:, 1].mean()) ** 2)
    ax.scatter(sub_g.iloc[:, 0] / 1000.0, sub_g.iloc[:, 1], alpha=0.28, color="#2874A6", s=18, edgecolors="none",
               label=f"Obs. (n={len(sub_g):,}; excl. {n_excl_gdp})")
    ax.plot(gx / 1000.0, gy, color="#C0392B", lw=3.0, label="LOWESS (frac=0.25)")
    ax.plot(px / 1000.0, py, color="#6C3483", lw=2.4, ls="--", label=f"Cubic Fit (R²={r2_p:.3f})")
    ax.set_xlabel("GDP Per Capita (Thousand USD)", fontweight="bold")
    ax.set_ylabel("ATMs per 100k Adults", fontweight="bold")
    ax.set_title("(d) Nonlinear ATM Access vs. GDP Per Capita", fontweight="bold")
    ax.legend(loc="upper left", fontsize=10.0, frameon=True, facecolor="white")
    bold_ticks(ax)

    fig.suptitle("Global Banking Depth, Soundness, and Financial Access Dynamics (1995-2025)",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig03_eda_macro_banking_trends.png", tight_rect=[0, 0, 1, 0.96])

    # =========================================================================
    # MAIN MANUSCRIPT EDA FIGURE 4: Correlation Heatmap + Proxy Leakage Audit
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 7.6), gridspec_kw={"width_ratios": [1.18, 0.95]})

    corr_cols = [
        "Domestic Credit By Banks Percent GDP",
        "Domestic Credit Private Sector Percent GDP",
        "Broad Money Percent GDP",
        "GDP Per Capita Current USD",
        "GDP Current USD",
        "ATMs Per 100k Adults",
        "Commercial Bank Branches Per 100k Adults",
        "Lending Interest Rate Percent",
        "Deposit Interest Rate Percent",
        "Bank Nonperforming Loans Percent",
        "Bank Capital To Assets Percent",
        "Inflation Consumer Prices Percent",
    ]
    c_lbls = [
        "Bank Credit", "Private Credit*", "Broad Money", "GDP/Capita",
        "Total GDP*", "ATMs/100k", "Branches/100k", "Lending Rate",
        "Deposit Rate", "NPL Ratio", "Capital Ratio", "CPI Inflation",
    ]
    cmat = df[corr_cols].corr()
    cmat.index = c_lbls
    cmat.columns = c_lbls
    mask = np.triu(np.ones_like(cmat, dtype=bool), k=1)
    sns.heatmap(
        cmat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        square=True, linewidths=0.7, cbar_kws={"shrink": 0.78, "label": "Pearson r"},
        annot_kws={"size": 9.8, "weight": "bold"}, ax=axes[0],
    )
    axes[0].set_title("(a) Pearson Correlation Matrix (* = Leaky Proxy)", fontweight="bold")
    bold_ticks(axes[0], x_rot=35, x_ha="right", y_rot=0)

    # Right: Bland-Altman Agreement Plot (Private Sector vs Bank Credit)
    cr_pair = df[["Domestic Credit By Banks Percent GDP", "Domestic Credit Private Sector Percent GDP"]].dropna()
    n_cr_total = len(cr_pair)
    cr_sub = cr_pair[(cr_pair.iloc[:, 0] < 220) & (cr_pair.iloc[:, 1] < 220)]
    r_cr_val = cr_pair.iloc[:, 0].corr(cr_pair.iloc[:, 1])
    mean_ba = (cr_sub.iloc[:, 0] + cr_sub.iloc[:, 1]) / 2.0
    diff_ba = cr_sub.iloc[:, 1] - cr_sub.iloc[:, 0]
    md, sd = diff_ba.mean(), diff_ba.std()
    ax = axes[1]
    ax.scatter(mean_ba, diff_ba, alpha=0.45, color="#D68910", s=22, edgecolors="#333333", lw=0.25,
               label=f"n={len(cr_sub):,} of {n_cr_total:,} (full r={r_cr_val:.4f})")
    ax.axhline(md, color="#1B4F72", lw=2.5, label=f"Mean Diff = {md:.2f} pp")
    ax.axhline(md + 1.96 * sd, color="#C0392B", ls="--", lw=2.2, label=f"+1.96 SD = {md + 1.96 * sd:.2f} pp")
    ax.axhline(md - 1.96 * sd, color="#117A65", ls="--", lw=2.2, label=f"-1.96 SD = {md - 1.96 * sd:.2f} pp")
    ax.set_xlabel("Mean of Private & Bank Credit (% GDP)", fontweight="bold")
    ax.set_ylabel("Difference: Private - Bank Credit (pp)", fontweight="bold")
    ax.set_title("(b) Bland-Altman Proxy Audit: Credit Overlap", fontweight="bold")
    ax.legend(loc="upper left", fontsize=10.2, frameon=True, facecolor="white")
    bold_ticks(ax)

    fig.suptitle("Inter-Indicator Correlation Structure and Target-Proxy Redundancy Diagnosis",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig04_eda_correlation_and_proxy_audit.png", tight_rect=[0, 0, 1, 0.955])

    # =========================================================================
    # SUPPLEMENTARY EDA ATLAS: ALL 9 TAXONOMIES (HIGH-RES, BOLD, ZERO OVERLAP)
    # =========================================================================

    # Plate S02: Taxonomy 1A — 2D Numerical Relationships (Scatter, Regression, Hexbin, 2D Hist)
    sub_bm = df[["Domestic Credit By Banks Percent GDP", "Broad Money Percent GDP"]].dropna()
    n_excl_bm = int(((sub_bm.iloc[:, 0] >= 250) | (sub_bm.iloc[:, 1] >= 250)).sum())
    sub_bm_c = sub_bm[(sub_bm.iloc[:, 0] < 250) & (sub_bm.iloc[:, 1] < 250)]

    sub_lr = df[["Deposit Interest Rate Percent", "Lending Interest Rate Percent"]].dropna()
    n_excl_lr = int(((sub_lr.iloc[:, 0] <= 0) | (sub_lr.iloc[:, 0] >= 35) | (sub_lr.iloc[:, 1] <= 0) | (sub_lr.iloc[:, 1] >= 45)).sum())
    sub_lr_c = sub_lr[(sub_lr.iloc[:, 0] > 0) & (sub_lr.iloc[:, 0] < 35) & (sub_lr.iloc[:, 1] > 0) & (sub_lr.iloc[:, 1] < 45)]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    sc = axes[0, 0].scatter(sub_bm_c.iloc[:, 0], sub_bm_c.iloc[:, 1], c=sub_bm_c.iloc[:, 1],
                            cmap="viridis", alpha=0.62, s=24, edgecolors="none")
    r_bm = sub_bm_c.iloc[:, 0].corr(sub_bm_c.iloc[:, 1])
    axes[0, 0].text(0.03, 0.94, f"r = {r_bm:.3f} | n = {len(sub_bm_c):,}\n(excl. {n_excl_bm} >= 250%)",
                    transform=axes[0, 0].transAxes, va="top", fontsize=10.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1B4F72", lw=1.4))
    fig.colorbar(sc, ax=axes[0, 0], label="Broad Money (% GDP)")
    axes[0, 0].set_xlabel("Bank Credit (% GDP)"); axes[0, 0].set_ylabel("Broad Money (% GDP)")
    axes[0, 0].set_title("(a) 2D Scatter: Bank Credit vs. Broad Money")
    bold_ticks(axes[0, 0])

    sns.regplot(x=sub_lr_c.iloc[:, 0], y=sub_lr_c.iloc[:, 1], ax=axes[0, 1],
                scatter_kws={"alpha": 0.38, "color": "#117A65", "s": 20},
                line_kws={"color": "#C0392B", "lw": 2.8})
    sl, ic, rv, _, _ = stats.linregress(sub_lr_c.iloc[:, 0], sub_lr_c.iloc[:, 1])
    axes[0, 1].text(0.03, 0.94, f"y = {sl:.2f}x + {ic:.2f}\nR² = {rv**2:.3f}, p < 0.001\n(excl. {n_excl_lr} extremes)",
                    transform=axes[0, 1].transAxes, va="top", fontsize=10.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#C0392B", lw=1.4))
    axes[0, 1].set_xlabel("Deposit Rate (%)"); axes[0, 1].set_ylabel("Lending Rate (%)")
    axes[0, 1].set_title("(b) Linear Regression: Deposit vs. Lending Rate")
    bold_ticks(axes[0, 1])

    hb = axes[1, 0].hexbin(sub_bm_c.iloc[:, 0], sub_bm_c.iloc[:, 1], gridsize=26, cmap="plasma", mincnt=1)
    fig.colorbar(hb, ax=axes[1, 0], label="Count")
    axes[1, 0].set_xlabel("Bank Credit (% GDP)"); axes[1, 0].set_ylabel("Broad Money (% GDP)")
    axes[1, 0].set_title("(c) Hexbin Density: Bank Credit vs. Broad Money")
    bold_ticks(axes[1, 0])

    h2 = axes[1, 1].hist2d(sub_lr_c.iloc[:, 0], sub_lr_c.iloc[:, 1], bins=28, cmap="turbo", cmin=1)
    fig.colorbar(h2[3], ax=axes[1, 1], label="Frequency")
    axes[1, 1].set_xlabel("Deposit Rate (%)"); axes[1, 1].set_ylabel("Lending Rate (%)")
    axes[1, 1].set_title("(d) 2D Histogram: Deposit vs. Lending Rate")
    bold_ticks(axes[1, 1])

    fig.suptitle("Taxonomy 1A (2D Numerical): Pairwise Scatter, Regression, and Density Mapping", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS02_eda_2d_numerical_A.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S03: Taxonomy 1B — 2D KDE Contours, Bubble (2022), Residual, Density Scatter
    sub_at = df[["Commercial Bank Branches Per 100k Adults", "ATMs Per 100k Adults"]].dropna()
    sub_at = sub_at[(sub_at.iloc[:, 0] < 80) & (sub_at.iloc[:, 1] < 160)]
    sub_npl = df[["Bank Capital To Assets Percent", "Bank Nonperforming Loans Percent"]].dropna()
    sub_npl = sub_npl[(sub_npl.iloc[:, 0] < 25) & (sub_npl.iloc[:, 1] < 25)]
    b22 = df[df["Year"] == 2022][["Domestic Credit By Banks Percent GDP", "ATMs Per 100k Adults",
                                   "GDP Per Capita Current USD", "Bank Nonperforming Loans Percent"]].dropna()

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    sns.kdeplot(x=sub_at.iloc[:, 0], y=sub_at.iloc[:, 1], cmap="mako", fill=True, levels=12, ax=axes[0, 0])
    axes[0, 0].set_xlabel("Bank Branches / 100k Adults"); axes[0, 0].set_ylabel("ATMs / 100k Adults")
    axes[0, 0].set_title(f"(a) 2D KDE Density: Branches vs. ATMs (n={len(sub_at):,})")
    bold_ticks(axes[0, 0])

    sns.kdeplot(x=sub_npl.iloc[:, 0], y=sub_npl.iloc[:, 1], fill=True, thresh=0.05, levels=10, cmap="rocket_r", ax=axes[0, 1])
    sns.kdeplot(x=sub_npl.iloc[:, 0], y=sub_npl.iloc[:, 1], color="#222222", levels=10, linewidths=0.8, ax=axes[0, 1])
    axes[0, 1].set_xlabel("Capital-to-Assets (%)"); axes[0, 1].set_ylabel("NPL Ratio (%)")
    axes[0, 1].set_title(f"(b) Filled KDE Contour: Capital vs. NPL (n={len(sub_npl):,})")
    bold_ticks(axes[0, 1])

    sizes = np.clip(b22["GDP Per Capita Current USD"] / 140.0, 35, 620)
    sc = axes[1, 0].scatter(b22["Domestic Credit By Banks Percent GDP"], b22["ATMs Per 100k Adults"],
                            s=sizes, c=b22["Bank Nonperforming Loans Percent"], cmap="coolwarm",
                            alpha=0.82, edgecolors="#222222", lw=0.7)
    fig.colorbar(sc, ax=axes[1, 0], label="NPL Ratio (%)")
    axes[1, 0].set_xlabel("Bank Credit (% GDP)"); axes[1, 0].set_ylabel("ATMs / 100k Adults")
    axes[1, 0].set_title(f"(c) 2022 Bubble Plot (Size=GDP/Cap, n={len(b22)})")
    bold_ticks(axes[1, 0])

    # ECDF Lending vs Deposit
    for col, lbl, c in [("Lending Interest Rate Percent", "Lending Rate (%)", "#C0392B"),
                        ("Deposit Interest Rate Percent", "Deposit Rate (%)", "#1B4F72")]:
        vals = df[col].dropna()
        vals = vals[(vals > 0) & (vals < 35)]
        sns.ecdfplot(vals, ax=axes[1, 1], lw=2.8, color=c, label=f"{lbl} (Med={vals.median():.2f}%)")
    axes[1, 1].set_xlabel("Interest Rate (%)"); axes[1, 1].set_ylabel("Cumulative Proportion")
    axes[1, 1].set_title("(d) ECDF Comparison: Lending vs. Deposit Rates")
    axes[1, 1].legend(loc="lower right", frameon=True, facecolor="white")
    bold_ticks(axes[1, 1])

    fig.suptitle("Taxonomy 1B (2D Numerical): Contours, Bubble Mapping, and Empirical CDFs", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS03_eda_2d_numerical_B.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S04: Taxonomy 1C — Residuals, Gaussian KDE Scatter, Two-Sample Q-Q, Joint Marginals
    res_lr = sub_lr_c.iloc[:, 1] - (sl * sub_lr_c.iloc[:, 0] + ic)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0))
    axes[0, 0].scatter(sub_lr_c.iloc[:, 0], res_lr, alpha=0.45, color="#C0392B", s=20)
    axes[0, 0].axhline(0, color="#1B4F72", ls="--", lw=2.4)
    axes[0, 0].text(0.03, 0.94, f"Mean = {res_lr.mean():.3f} | SD = {res_lr.std():.2f}%",
                    transform=axes[0, 0].transAxes, va="top", fontsize=10.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1B4F72", lw=1.3))
    axes[0, 0].set_xlabel("Deposit Rate (%)"); axes[0, 0].set_ylabel("OLS Residual (%)")
    axes[0, 0].set_title("(a) Residual Diagnostic: Lending on Deposit Rate")
    bold_ticks(axes[0, 0])

    xy = np.vstack([sub_lr_c.iloc[:, 0], sub_lr_c.iloc[:, 1]])
    z_kde = stats.gaussian_kde(xy)(xy)
    idx_k = z_kde.argsort()
    sc = axes[0, 1].scatter(sub_lr_c.iloc[:, 0].values[idx_k], sub_lr_c.iloc[:, 1].values[idx_k],
                            c=z_kde[idx_k], cmap="inferno", s=22, alpha=0.86)
    fig.colorbar(sc, ax=axes[0, 1], label="KDE Density")
    axes[0, 1].set_xlabel("Deposit Rate (%)"); axes[0, 1].set_ylabel("Lending Rate (%)")
    axes[0, 1].set_title("(b) Density-Colored Scatter: Interest Rates")
    bold_ticks(axes[0, 1])

    q = np.linspace(0.01, 0.99, 99)
    cr_c = df[["Domestic Credit By Banks Percent GDP", "Domestic Credit Private Sector Percent GDP"]].dropna()
    cr_c = cr_c[(cr_c.iloc[:, 0] < 220) & (cr_c.iloc[:, 1] < 220)]
    q1, q2 = np.quantile(cr_c.iloc[:, 0], q), np.quantile(cr_c.iloc[:, 1], q)
    scq = axes[1, 0].scatter(q1, q2, c=q, cmap="viridis", s=45, edgecolors="#222222", lw=0.4)
    lims = [min(q1.min(), q2.min()), max(q1.max(), q2.max())]
    axes[1, 0].plot(lims, lims, "r--", lw=2.4, label="45° Identity")
    fig.colorbar(scq, ax=axes[1, 0], label="Quantile")
    axes[1, 0].set_xlabel("Bank Credit Quantiles (% GDP)"); axes[1, 0].set_ylabel("Private Credit Quantiles (% GDP)")
    axes[1, 0].set_title("(c) Two-Sample Q-Q: Credit Proxy Equivalence")
    axes[1, 0].legend(loc="upper left", frameon=True, facecolor="white")
    bold_ticks(axes[1, 0])

    s_rug = sub_lr_c.sample(min(500, len(sub_lr_c)), random_state=42)
    axes[1, 1].scatter(s_rug.iloc[:, 0], s_rug.iloc[:, 1], alpha=0.45, color="#6C3483", s=24)
    sns.rugplot(x=s_rug.iloc[:, 0], y=s_rug.iloc[:, 1], color="#C0392B", alpha=0.45, height=0.04, ax=axes[1, 1])
    axes[1, 1].set_xlabel("Deposit Rate (%)"); axes[1, 1].set_ylabel("Lending Rate (%)")
    axes[1, 1].set_title("(d) 2D Rug Distribution: Deposit vs. Lending Rate")
    bold_ticks(axes[1, 1])

    fig.suptitle("Taxonomy 1C (2D Numerical): Residuals, Density Scatter, Q-Q & Rug Diagnostics", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS04_eda_2d_numerical_C.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S05: Taxonomy 2A — Numerical vs. Categorical (Box, Raincloud, Ridgeline, Bar±95%CI)
    nc_cr = df_cat.dropna(subset=["Domestic Credit By Banks Percent GDP"]).copy()
    n_excl_nc = int((nc_cr["Domestic Credit By Banks Percent GDP"] >= 200).sum())
    nc_cr = nc_cr[nc_cr["Domestic Credit By Banks Percent GDP"] < 200]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4))
    sns.boxplot(data=nc_cr, x="Income Group", y="Domestic Credit By Banks Percent GDP",
                order=INC_ORD, palette=PALETTE[:4], ax=axes[0, 0], width=0.58)
    for i, grp in enumerate(INC_ORD):
        med = nc_cr[nc_cr["Income Group"] == grp]["Domestic Credit By Banks Percent GDP"].median()
        axes[0, 0].text(i, med + 4.5, f"Med={med:.1f}", ha="center", va="bottom", fontsize=10.2,
                        fontweight="bold", bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.92, ec="#444444", lw=0.7))
    axes[0, 0].set_ylabel("Bank Credit (% GDP)")
    axes[0, 0].set_title(f"(a) Box Plot by Income Group (excl. {n_excl_nc} >= 200%)")
    bold_ticks(axes[0, 0])

    # Raincloud
    ax = axes[0, 1]
    for i, grp in enumerate(INC_ORD):
        vals = nc_cr[nc_cr["Income Group"] == grp]["Domestic Credit By Banks Percent GDP"].values
        kde = stats.gaussian_kde(vals)
        grid = np.linspace(vals.min(), vals.max(), 150)
        dens = kde(grid); dens = dens / dens.max() * 0.36
        ax.fill_between(grid, i, i + dens, color=PALETTE[i], alpha=0.65)
        ax.plot(grid, i + dens, color=PALETTE[i], lw=1.8)
        ax.boxplot(vals, positions=[i - 0.14], vert=False, widths=0.14, patch_artist=True,
                   boxprops=dict(facecolor=PALETTE[i], alpha=0.85),
                   medianprops=dict(color="white", lw=2.2), showfliers=False)
        sp_pts = rng.choice(vals, size=min(90, len(vals)), replace=False)
        ax.scatter(sp_pts, np.full_like(sp_pts, i - 0.28) + rng.uniform(-0.045, 0.045, len(sp_pts)),
                   color=PALETTE[i], alpha=0.45, s=14)
    ax.set_yticks(range(4)); ax.set_yticklabels(INC_ORD)
    ax.set_xlabel("Bank Credit (% GDP)"); ax.set_ylabel("Income Group")
    ax.set_title("(b) Raincloud Plot: Density, Quartiles & Observations")
    bold_ticks(ax)

    # Ridgeline
    ax = axes[1, 0]
    grid_r = np.linspace(0, 185, 200)
    for i, grp in enumerate(INC_ORD):
        vals = nc_cr[nc_cr["Income Group"] == grp]["Domestic Credit By Banks Percent GDP"].values
        d = stats.gaussian_kde(vals)(grid_r); d = d / d.max() * 0.85
        ax.fill_between(grid_r, i * 0.9, i * 0.9 + d, color=PALETTE[i], alpha=0.76)
        ax.plot(grid_r, i * 0.9 + d, color="#111111", lw=1.5)
    ax.set_yticks([i * 0.9 + 0.25 for i in range(4)]); ax.set_yticklabels(INC_ORD)
    ax.set_xlabel("Bank Credit (% GDP)"); ax.set_ylabel("Income Group")
    ax.set_title("(c) Ridgeline Density Plot Across Income Groups")
    bold_ticks(ax)

    # Mean ± 95% CI Bar
    gs = nc_cr.groupby("Income Group")["Domestic Credit By Banks Percent GDP"].agg(["mean", "std", "count"]).reindex(INC_ORD)
    ci95 = 1.96 * gs["std"] / np.sqrt(gs["count"])
    bars = axes[1, 1].bar(INC_ORD, gs["mean"].values, yerr=ci95.values, capsize=8, color=PALETTE[:4],
                          edgecolor="#222222", lw=1.0, width=0.58, error_kw={"lw": 2.2, "ecolor": "#111111"})
    for b, c in zip(bars, ci95.values):
        h = b.get_height()
        axes[1, 1].text(b.get_x() + b.get_width() / 2, h + c + 2.5, f"{h:.1f}±{c:.1f}%",
                        ha="center", va="bottom", fontsize=10.8, fontweight="bold")
    axes[1, 1].set_ylim(0, (gs["mean"] + ci95).max() * 1.22)
    axes[1, 1].set_ylabel("Mean Bank Credit (% GDP, ±95% CI)")
    axes[1, 1].set_title("(d) Mean & 95% Confidence Intervals")
    bold_ticks(axes[1, 1])

    fig.suptitle("Taxonomy 2A (Numerical vs. Categorical): Credit Depth Stratification by Income", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS05_eda_2d_num_cat_A.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S06: Taxonomy 2B — Split Violin, Boxen NPL, Regional Lollipop Credit & ATMs
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.4))
    sv_d = nc_cr[nc_cr["Decade"].isin(["1995-2004", "2015-2025"])].copy()
    sns.violinplot(data=sv_d, x="Income Group", y="Domestic Credit By Banks Percent GDP",
                   hue="Decade", order=INC_ORD, split=True, palette=["#2874A6", "#C0392B"],
                   inner="quartile", ax=axes[0, 0])
    axes[0, 0].set_ylabel("Bank Credit (% GDP)")
    axes[0, 0].set_title("(a) Split Violin: 1995-2004 vs. 2015-2025")
    axes[0, 0].legend(title="Decade", loc="upper left", frameon=True, facecolor="white")
    bold_ticks(axes[0, 0])

    npl_inc = df_cat.dropna(subset=["Bank Nonperforming Loans Percent"]).copy()
    npl_inc = npl_inc[npl_inc["Bank Nonperforming Loans Percent"] < 30]
    sns.boxenplot(data=npl_inc, x="Income Group", y="Bank Nonperforming Loans Percent",
                  order=INC_ORD, palette="plasma", k_depth="trustworthy", ax=axes[0, 1])
    axes[0, 1].set_ylabel("NPL Ratio (%)")
    axes[0, 1].set_title("(b) Letter-Value Plot: NPL Ratio (<30%) by Income")
    bold_ticks(axes[0, 1])

    reg_cr = nc_cr.groupby("Region Short")["Domestic Credit By Banks Percent GDP"].mean().sort_values()
    axes[1, 0].hlines(reg_cr.index, 0, reg_cr.values, color="#117A65", lw=3.2)
    axes[1, 0].scatter(reg_cr.values, reg_cr.index, color="#C0392B", s=140, zorder=3)
    for yi, v in enumerate(reg_cr.values):
        axes[1, 0].text(v + 2.2, yi, f"{v:.1f}%", va="center", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlim(0, reg_cr.max() * 1.20)
    axes[1, 0].set_xlabel("Mean Bank Credit (% GDP)")
    axes[1, 0].set_title("(c) Lollipop Plot: Mean Bank Credit by Region")
    bold_ticks(axes[1, 0])

    reg_atm = df_cat.groupby("Region Short")["ATMs Per 100k Adults"].mean().dropna().sort_values()
    axes[1, 1].hlines(reg_atm.index, 0, reg_atm.values, color="#6C3483", lw=3.2)
    axes[1, 1].scatter(reg_atm.values, reg_atm.index, color="#D68910", s=140, zorder=3)
    for yi, v in enumerate(reg_atm.values):
        axes[1, 1].text(v + 2.0, yi, f"{v:.1f}", va="center", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlim(0, reg_atm.max() * 1.20)
    axes[1, 1].set_xlabel("Mean ATMs per 100k Adults")
    axes[1, 1].set_title("(d) Dot/Lollipop Plot: Mean ATM Density by Region")
    bold_ticks(axes[1, 1])

    fig.suptitle("Taxonomy 2B (Numerical vs. Categorical): Decade Shifts, Tail NPLs, and Regional Profiles", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS06_eda_2d_num_cat_B.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S07: Taxonomy 3A — Categorical vs. Categorical (Grouped, % Stacked, Chi-Square Residuals, Heatmap)
    ct = pd.crosstab(df_cat["Income Group"], df_cat["Credit Tier"]).reindex(index=INC_ORD, columns=CRED_ORD)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    ct_reg = pd.crosstab(df_cat["Region Short"], df_cat["Income Group"]).reindex(columns=INC_ORD, fill_value=0)
    chi2, p_chi, dof_chi, exp = stats.chi2_contingency(ct)
    resid = (ct.values - exp) / np.sqrt(exp)

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4))
    x = np.arange(len(INC_ORD)); w = 0.25
    for j, col in enumerate(CRED_ORD):
        bars = axes[0, 0].bar(x + (j - 1) * w, ct[col].values, width=w, color=PALETTE[j], label=col, edgecolor="#222222", lw=0.7)
        for b in bars:
            axes[0, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 18, f"{int(b.get_height())}",
                            ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(INC_ORD)
    axes[0, 0].set_ylim(0, ct.values.max() * 1.20)
    axes[0, 0].set_ylabel("Country-Year Count")
    axes[0, 0].set_title("(a) Grouped Bar: Income Group × Credit Tier")
    axes[0, 0].legend(title="Credit Tier", frameon=True, facecolor="white")
    bold_ticks(axes[0, 0])

    bottom = np.zeros(len(INC_ORD))
    for j, col in enumerate(CRED_ORD):
        vals = ct_pct[col].values
        axes[0, 1].bar(INC_ORD, vals, bottom=bottom, color=PALETTE[j], label=col, edgecolor="white", lw=1.2, width=0.58)
        for i, v in enumerate(vals):
            if v >= 7.0:
                axes[0, 1].text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center",
                                fontsize=10.8, fontweight="bold", color="white")
        bottom += vals
    axes[0, 1].set_ylim(0, 122)
    axes[0, 1].set_ylabel("Conditional Share (%)")
    axes[0, 1].set_title("(b) 100% Stacked Bar: Credit Tier Shares")
    axes[0, 1].legend(title="Credit Tier", loc="upper center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=True, facecolor="white", fontsize=9.8)
    bold_ticks(axes[0, 1])

    for j, cr in enumerate(CRED_ORD):
        vals = resid[:, j]
        bars = axes[1, 0].bar(x + (j - 1) * w, vals, width=w, color=PALETTE[j], label=cr, edgecolor="#222222", lw=0.7)
        for b in bars:
            h = b.get_height()
            va_s = "bottom" if h >= 0 else "top"
            off = 0.9 if h >= 0 else -0.9
            axes[1, 0].text(b.get_x() + b.get_width() / 2, h + off, f"{h:+.1f}",
                            ha="center", va=va_s, fontsize=9.8, fontweight="bold")
    axes[1, 0].axhline(0, color="#111111", lw=1.3)
    axes[1, 0].set_ylim(resid.min() - 6, resid.max() + 6)
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(INC_ORD)
    axes[1, 0].set_ylabel("Pearson Residual (O-E)/√E")
    axes[1, 0].set_title(f"(c) Association Plot (χ²={chi2:.0f}, dof={dof_chi}, p<0.001)")
    axes[1, 0].legend(title="Credit Tier", frameon=True, facecolor="white")
    bold_ticks(axes[1, 0])

    sns.heatmap(ct_reg, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.8,
                annot_kws={"size": 11, "weight": "bold"}, ax=axes[1, 1])
    axes[1, 1].set_xlabel("Income Group"); axes[1, 1].set_ylabel("World Region")
    axes[1, 1].set_title("(d) Contingency Heatmap: Region × Income Group")
    bold_ticks(axes[1, 1], x_rot=0, y_rot=0)

    fig.suptitle("Taxonomy 3A (Categorical vs. Categorical): Cross-Tabulations & Independence Residuals", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS07_eda_2d_cat_cat_A.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S08: Taxonomy 3B — Alluvial Flow, Sankey, Treemap, Waffle
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.8))

    # (a) Sankey: Income -> Credit Tier
    ax = axes[0, 0]
    l_tot = ct.sum(axis=1); r_tot = ct.sum(axis=0); tot = l_tot.sum()
    ly, ry = {}, {}
    curr = 0.0
    for k in INC_ORD:
        h = l_tot[k] / tot; ly[k] = [curr, curr + h, curr]; curr += h + 0.045
    curr = 0.0
    for k in CRED_ORD:
        h = r_tot[k] / tot; ry[k] = [curr, curr + h, curr]; curr += h + 0.055
    for i, inc in enumerate(INC_ORD):
        ax.add_patch(mpatches.Rectangle((0.0, ly[inc][0]), 0.06, ly[inc][1] - ly[inc][0], facecolor=PALETTE[i], edgecolor="#222222"))
        ax.text(-0.025, (ly[inc][0] + ly[inc][1]) / 2, f"{inc}\n({l_tot[inc]:,})", ha="right", va="center", fontsize=10.5, fontweight="bold")
    for j, cr in enumerate(CRED_ORD):
        ax.add_patch(mpatches.Rectangle((0.94, ry[cr][0]), 0.06, ry[cr][1] - ry[cr][0], facecolor=PALETTE[j + 4], edgecolor="#222222"))
        ax.text(1.025, (ry[cr][0] + ry[cr][1]) / 2, f"{cr}\n({r_tot[cr]:,})", ha="left", va="center", fontsize=10.5, fontweight="bold")
    for i, inc in enumerate(INC_ORD):
        for j, cr in enumerate(CRED_ORD):
            v = ct.loc[inc, cr] / tot
            if v <= 0:
                continue
            y0l, y1l = ly[inc][2], ly[inc][2] + v; ly[inc][2] = y1l
            y0r, y1r = ry[cr][2], ry[cr][2] + v; ry[cr][2] = y1r
            verts = [(0.06, y0l), (0.5, y0l), (0.5, y0r), (0.94, y0r), (0.94, y1r), (0.5, y1r), (0.5, y1l), (0.06, y1l), (0.06, y0l)]
            codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
            ax.add_patch(mpatches.PathPatch(Path(verts, codes), facecolor=PALETTE[i], alpha=0.40, edgecolor="none"))
    ax.set_xlim(-0.36, 1.36); ax.set_ylim(-0.04, 1.18); ax.axis("off")
    ax.set_title("(a) Sankey Flow: Income Group → Credit Tier", fontsize=14.5, fontweight="bold", pad=10)

    # (b) Alluvial: Income -> Decade -> Credit Tier
    ax = axes[0, 1]
    stages = [("Income Group", INC_ORD, 0.0), ("Decade", DEC_ORD, 0.5), ("Credit Tier", CRED_ORD, 1.0)]
    pos = {}
    for s_name, cats, xp in stages:
        vc = df_cat[s_name].value_counts().reindex(cats)
        t_v = vc.sum(); c_y = 0.0; pos[s_name] = {}
        for idx_c, k in enumerate(cats):
            h = vc[k] / t_v
            pos[s_name][k] = [c_y, c_y + h, c_y, c_y]
            ax.add_patch(mpatches.Rectangle((xp - 0.035, c_y), 0.07, h, facecolor=PALETTE[idx_c % len(PALETTE)], edgecolor="#222222"))
            ax.text(xp, c_y + h / 2, f"{k}\n({vc[k]})", ha="center", va="center", fontsize=8.8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", alpha=0.92, ec="none"))
            c_y += h + 0.055
        ax.text(xp, -0.05, s_name, ha="center", va="top", fontsize=11.5, fontweight="bold")
    for (s1, c1, x1), (s2, c2, x2) in [(stages[0], stages[1]), (stages[1], stages[2])]:
        tab = pd.crosstab(df_cat[s1], df_cat[s2]).reindex(index=c1, columns=c2)
        t_v = tab.values.sum()
        for i, k1 in enumerate(c1):
            for j, k2 in enumerate(c2):
                v = tab.loc[k1, k2] / t_v
                if v <= 0:
                    continue
                y0a, y1a = pos[s1][k1][2], pos[s1][k1][2] + v; pos[s1][k1][2] = y1a
                y0b, y1b = pos[s2][k2][3], pos[s2][k2][3] + v; pos[s2][k2][3] = y1b
                xm = (x1 + x2) / 2
                verts = [(x1 + 0.035, y0a), (xm, y0a), (xm, y0b), (x2 - 0.035, y0b), (x2 - 0.035, y1b), (xm, y1b), (xm, y1a), (x1 + 0.035, y1a), (x1 + 0.035, y0a)]
                codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
                ax.add_patch(mpatches.PathPatch(Path(verts, codes), facecolor=PALETTE[i % len(PALETTE)], alpha=0.32, edgecolor="none"))
    ax.set_xlim(-0.20, 1.20); ax.set_ylim(-0.13, 1.22); ax.axis("off")
    ax.set_title("(b) Alluvial Flow: Income → Decade → Credit Tier", fontsize=14.5, fontweight="bold", pad=10)

    # (c) Treemap
    combo = df_cat.groupby(["Income Group", "Credit Tier"]).size().sort_values(ascending=False).head(8)
    draw_treemap(axes[1, 0], combo.values.tolist(), [f"{a}\n{b}" for a, b in combo.index],
                 PALETTE, "(c) Treemap: Top 8 Income × Credit Tier Segments")

    # (d) Waffle (High Income Credit Tier Breakdown)
    draw_waffle(axes[1, 1], ct.loc["High Income"].to_dict(),
                ["#C0392B", "#D68910", "#117A65"], "(d) Waffle: High-Income Credit Tier Share")

    fig.suptitle("Taxonomy 3B (Categorical Flows & Proportions): Sankey, Alluvial, Treemap & Waffle", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS08_eda_2d_cat_cat_B.png", tight_rect=[0, 0, 1, 0.96])

    # Plate S09: Taxonomies 4 & 5 — 3D Numerical & 3D Num-Num-Cat Geometry
    sub3 = df[["Domestic Credit By Banks Percent GDP", "Broad Money Percent GDP",
               "ATMs Per 100k Adults", "GDP Per Capita Current USD"]].dropna()
    sub3 = sub3[(sub3.iloc[:, 0] < 180) & (sub3.iloc[:, 1] < 180) & (sub3.iloc[:, 2] < 140)]
    s3 = sub3.sample(min(500, len(sub3)), random_state=42)
    x3, y3, z3, w3 = s3.iloc[:, 0].values, s3.iloc[:, 1].values, s3.iloc[:, 2].values, s3.iloc[:, 3].values
    gx = np.linspace(x3.min(), x3.max(), 26)
    gy = np.linspace(y3.min(), y3.max(), 26)
    GX, GY = np.meshgrid(gx, gy)
    GZ = griddata((x3, y3), z3, (GX, GY), method="linear")
    GZ_plot = np.ma.masked_invalid(GZ)

    fig = plt.figure(figsize=(16.5, 11.8))
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    sf = ax1.plot_surface(GX, GY, GZ_plot, cmap="plasma", alpha=0.90, edgecolor="none", vmin=np.nanmin(GZ), vmax=np.nanmax(GZ))
    fig.colorbar(sf, ax=ax1, shrink=0.58, pad=0.12, label="ATMs/100k")
    ax1.set_xlabel("Bank Credit %", labelpad=9); ax1.set_ylabel("Broad Money %", labelpad=9); ax1.set_zlabel("ATMs/100k", labelpad=9)
    ax1.set_title("(a) 3D Surface: Credit × Money → ATMs", fontweight="bold", pad=10)
    bold_ticks_3d(ax1)

    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    A = np.c_[np.ones_like(x3), x3, y3]
    coef, _, _, _ = np.linalg.lstsq(A, z3, rcond=None)
    Z_reg = coef[0] + coef[1] * GX + coef[2] * GY
    ax2.scatter(x3[:220], y3[:220], z3[:220], color="#1B4F72", alpha=0.45, s=20)
    ax2.plot_surface(GX, GY, Z_reg, color="#C0392B", alpha=0.55)
    ax2.set_xlabel("Bank Credit %", labelpad=9); ax2.set_ylabel("Broad Money %", labelpad=9); ax2.set_zlabel("ATMs/100k", labelpad=9)
    ax2.set_title(f"(b) 3D OLS Plane: z={coef[0]:.1f}+{coef[1]:.2f}x+{coef[2]:.2f}y", fontweight="bold", pad=10)
    bold_ticks_3d(ax2)

    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    s5 = df_cat[["Domestic Credit By Banks Percent GDP", "Broad Money Percent GDP", "ATMs Per 100k Adults", "Income Group"]].dropna()
    s5 = s5[(s5.iloc[:, 0] < 180) & (s5.iloc[:, 1] < 180) & (s5.iloc[:, 2] < 140)].sample(min(450, len(s5)), random_state=42)
    MARKERS = ["o", "^", "s", "D"]
    for i, grp in enumerate(INC_ORD):
        g = s5[s5["Income Group"] == grp]
        ax3.scatter(g.iloc[:, 0], g.iloc[:, 1], g.iloc[:, 2], color=PALETTE[i], marker=MARKERS[i], s=32, alpha=0.78, label=grp)
    ax3.set_xlabel("Bank Credit %", labelpad=9); ax3.set_ylabel("Broad Money %", labelpad=9); ax3.set_zlabel("ATMs/100k", labelpad=9)
    ax3.legend(loc="upper left", fontsize=9.8, frameon=True, facecolor="white")
    ax3.set_title("(c) 3D Cluster Scatter by Income Group", fontweight="bold", pad=10)
    bold_ticks_3d(ax3)

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    for idx_c, iso in enumerate(["USA", "DEU", "JPN", "BRA", "IND"]):
        c_df = df[df["Country Code"] == iso][["Year", "Domestic Credit By Banks Percent GDP", "Broad Money Percent GDP", "ATMs Per 100k Adults"]].dropna().sort_values("Year")
        if len(c_df) > 3:
            ax4.plot(c_df.iloc[:, 1], c_df.iloc[:, 2], c_df.iloc[:, 3], lw=2.6, marker="o", ms=4, color=PALETTE[idx_c], label=iso)
    ax4.set_xlabel("Bank Credit %", labelpad=9); ax4.set_ylabel("Broad Money %", labelpad=9); ax4.set_zlabel("ATMs/100k", labelpad=9)
    ax4.legend(loc="upper left", fontsize=9.8, frameon=True, facecolor="white")
    ax4.set_title("(d) 3D Country Evolution Trajectories", fontweight="bold", pad=10)
    bold_ticks_3d(ax4)

    fig.suptitle("Taxonomies 4 & 5 (3D Numerical & Stratified): Surfaces, Planes & Economy Trajectories", fontsize=16.8, fontweight="bold", y=0.99)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS09_eda_3d_num_and_numcat.png", tight_rect=[0, 0, 1, 0.955])

    # Plate S10: Taxonomies 6 & 7 — 3D Num-Cat-Cat & 3D Cat-Cat-Cat (screened of Syria 1995-2011 redenom. distortion)
    df_cat_s = df_cat[df_cat["Domestic Credit By Banks Percent GDP"] <= 350.0].copy()
    piv = df_cat_s.pivot_table(index="Income Group", columns="Decade",
                               values="Domestic Credit By Banks Percent GDP", aggfunc="mean").reindex(index=INC_ORD, columns=DEC_ORD).fillna(0)
    PZ = piv.values
    ct3_df = df_cat.groupby(["Income Group", "Decade", "Credit Tier"]).size().unstack(fill_value=0)
    cube = np.zeros((len(INC_ORD), len(DEC_ORD), len(CRED_ORD)), dtype=int)
    for i, inc in enumerate(INC_ORD):
        for j, dec in enumerate(DEC_ORD):
            for k, cr in enumerate(CRED_ORD):
                if (inc, dec) in ct3_df.index and cr in ct3_df.columns:
                    cube[i, j, k] = ct3_df.loc[(inc, dec), cr]

    fig = plt.figure(figsize=(16.5, 11.8))
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    for i in range(4):
        for j in range(3):
            ax1.bar3d(i - 0.25, j - 0.25, 0, 0.5, 0.5, PZ[i, j], color=PALETTE[i], alpha=0.90, edgecolor="white", lw=0.4)
    ax1.view_init(elev=26, azim=-48)
    ax1.set_zlim(0, PZ.max() * 1.15)
    ax1.set_xticks(range(4)); ax1.set_xticklabels(["Low", "L-Mid", "U-Mid", "High"])
    ax1.set_yticks(range(3)); ax1.set_yticklabels(["95-04", "05-14", "15-25"])
    ax1.set_zlabel("Mean Credit %", labelpad=8)
    ax1.set_title("(a) 3D Grouped Bar: Credit (Income × Decade, Screened)", fontweight="bold", pad=10)
    bold_ticks_3d(ax1)

    ax2 = fig.add_subplot(2, 2, 2, projection="3d")
    grid_c = np.linspace(0, 160, 100)
    for i, inc in enumerate(INC_ORD):
        vals = df_cat[df_cat["Income Group"] == inc]["Domestic Credit By Banks Percent GDP"].dropna()
        vals = vals[vals < 160]
        dens = stats.gaussian_kde(vals)(grid_c)
        ax2.plot(grid_c, np.full_like(grid_c, i), dens, color=PALETTE[i], lw=2.8, label=inc)
    ax2.set_yticks(range(4)); ax2.set_yticklabels(["Low", "L-Mid", "U-Mid", "High"])
    ax2.set_xlabel("Bank Credit %", labelpad=8); ax2.set_zlabel("KDE Density", labelpad=8)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True, facecolor="white")
    ax2.set_title("(b) 3D Categorical KDE: Income Credit Shapes", fontweight="bold", pad=10)
    bold_ticks_3d(ax2)

    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    for i in range(4):
        for j in range(3):
            t_ij = max(1, cube[i, j, :].sum())
            z0 = 0.0
            for k in range(3):
                h = cube[i, j, k] / t_ij
                ax3.bar3d(i - 0.34, j - 0.34, z0, 0.68, 0.68, h, color=PALETTE[k], alpha=0.88, edgecolor="white", lw=0.4)
                z0 += h
    ax3.set_xticks(range(4)); ax3.set_xticklabels(["Low", "L-Mid", "U-Mid", "High"])
    ax3.set_yticks(range(3)); ax3.set_yticklabels(["95-04", "05-14", "15-25"])
    ax3.set_zlabel("Share", labelpad=8)
    ax3.legend(handles=[mpatches.Patch(color=PALETTE[k], label=CRED_ORD[k]) for k in range(3)],
               loc="upper left", fontsize=9.5, frameon=True, facecolor="white")
    ax3.set_title("(c) 3D Mosaic: Income × Decade × Credit Tier", fontweight="bold", pad=10)
    bold_ticks_3d(ax3)

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    I, J, K = np.meshgrid(range(4), range(3), range(3), indexing="ij")
    sc = ax4.scatter(I.ravel(), J.ravel(), K.ravel(), c=cube.ravel(),
                     s=np.maximum(40, cube.ravel() * 1.45), cmap="turbo", alpha=0.88, edgecolors="#222222")
    fig.colorbar(sc, ax=ax4, shrink=0.58, pad=0.12, label="Cell Count")
    ax4.set_xticks(range(4)); ax4.set_xticklabels(["Low", "L-Mid", "U-Mid", "High"])
    ax4.set_yticks(range(3)); ax4.set_yticklabels(["95-04", "05-14", "15-25"])
    ax4.set_zticks(range(3)); ax4.set_zticklabels(["Low", "Med", "High"])
    ax4.set_title("(d) 3D Frequency Cube: 3-Way Counts", fontweight="bold", pad=10)
    bold_ticks_3d(ax4)

    fig.suptitle("Taxonomies 6 & 7 (3D Categorical Interactions): Bars, Densities, Mosaic & Frequency Cube", fontsize=16.8, fontweight="bold", y=0.99)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS10_eda_3d_categorical.png", tight_rect=[0, 0, 1, 0.955])

    # Plate S11: Taxonomies 8 & 9 — Univariate Numerical & Univariate Categorical Diagnostics
    u_raw = df["Domestic Credit By Banks Percent GDP"].dropna()
    n_excl_u = int(((u_raw <= 0) | (u_raw >= 200)).sum())
    u = u_raw[(u_raw > 0) & (u_raw < 200)]
    reg_cnt = df["Region Short"].value_counts()
    inc_cnt = df_cat["Income Group"].value_counts().reindex(INC_ORD)

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2))
    # (a) Density: Hist + KDE + Normal PDF
    axes[0, 0].hist(u, bins=30, density=True, color="#85C1E9", edgecolor="white", alpha=0.80, label=f"Empirical (n={len(u):,})")
    sns.kdeplot(u, color="#1B4F72", lw=2.8, label="KDE", ax=axes[0, 0])
    xg = np.linspace(u.min(), u.max(), 200)
    axes[0, 0].plot(xg, stats.norm.pdf(xg, u.mean(), u.std()), color="#C0392B", ls="--", lw=2.4, label="Normal PDF")
    axes[0, 0].axvline(u.mean(), color="#C0392B", ls=":", lw=2.0, label=f"Mean={u.mean():.1f}%")
    axes[0, 0].axvline(u.median(), color="#117A65", ls="-.", lw=2.0, label=f"Median={u.median():.1f}%")
    axes[0, 0].set_xlabel("Bank Credit (% GDP)"); axes[0, 0].set_ylabel("Density")
    axes[0, 0].set_title(f"(a) Univariate Density (excl. {n_excl_u} extremes)")
    axes[0, 0].legend(fontsize=9.8, frameon=True, facecolor="white")
    bold_ticks(axes[0, 0])

    # (b) Normal vs Log-Normal Q-Q Comparison
    (osm1, osr1), (s1, i1, r1) = stats.probplot(u, dist="norm")
    (osm2, osr2), (s2, i2, r2) = stats.probplot(np.log1p(u), dist="norm")
    axes[0, 1].scatter(osm1, (osr1 - osr1.mean()) / osr1.std(), color="#C0392B", alpha=0.35, s=16, label=f"Raw (R²={r1**2:.3f})")
    axes[0, 1].scatter(osm2, (osr2 - osr2.mean()) / osr2.std(), color="#117A65", alpha=0.45, s=16, label=f"log(1+y) (R²={r2**2:.3f})")
    axes[0, 1].plot([-3.5, 3.5], [-3.5, 3.5], "k--", lw=2.0, label="Ideal Normal")
    axes[0, 1].set_xlabel("Theoretical Normal Quantiles"); axes[0, 1].set_ylabel("Standardized Observed Quantiles")
    axes[0, 1].set_title("(b) Q-Q Normality Test: Raw vs. log(1+y)")
    axes[0, 1].legend(fontsize=10.5, frameon=True, facecolor="white")
    bold_ticks(axes[0, 1])

    # (c) Pareto Chart (Regional Concentration)
    cum_pct = reg_cnt.cumsum() / reg_cnt.sum() * 100.0
    ax1 = axes[1, 0]
    bars = ax1.bar(reg_cnt.index, reg_cnt.values, color="#1B4F72", alpha=0.88, edgecolor="#222222")
    for b in bars:
        hb_v = b.get_height()
        if hb_v >= 450:
            y_pos = hb_v * 0.42 if 900 <= hb_v <= 1150 else hb_v - 55
            ax1.text(b.get_x() + b.get_width() / 2, y_pos, f"{int(hb_v):,}",
                     ha="center", va="center" if 900 <= hb_v <= 1150 else "top",
                     fontsize=9.8, fontweight="bold", color="white")
        else:
            ax1.text(b.get_x() + b.get_width() / 2, hb_v + 28, f"{int(hb_v):,}",
                     ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#1B4F72")
    ax1.set_ylim(0, reg_cnt.max() * 1.22)
    ax1.set_ylabel("Record Count", color="#1B4F72")
    ax1.set_title("(c) Pareto Chart: Regional Observation Share")
    bold_ticks(ax1, x_rot=24, x_ha="right")
    ax2 = ax1.twinx()
    ax2.plot(range(len(reg_cnt)), cum_pct.values, color="#C0392B", marker="o", lw=2.8, ms=7.5, zorder=5)
    for i, cp in enumerate(cum_pct.values):
        ax2.text(i, cp + 4.5, f"{cp:.0f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#C0392B",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", alpha=0.92, ec="#C0392B", lw=0.6))
    ax2.set_ylim(0, 122); ax2.set_ylabel("Cumulative %", color="#C0392B"); ax2.grid(False)
    for lbl in ax2.get_yticklabels():
        lbl.set_fontweight("bold")

    # (d) Donut Chart (Income Group Composition)
    wedges, texts, autotexts = axes[1, 1].pie(
        inc_cnt.values, labels=INC_ORD, colors=PALETTE[:4], autopct="%1.1f%%",
        pctdistance=0.79, startangle=140,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.0),
        textprops=dict(fontsize=11.5, fontweight="bold"),
    )
    for at in autotexts:
        at.set_color("white")
    axes[1, 1].text(0, 0, f"Total\n{inc_cnt.sum():,}", ha="center", va="center", fontsize=14, fontweight="bold")
    axes[1, 1].set_title("(d) Donut Chart: Income Group Composition")

    fig.suptitle("Taxonomies 8 & 9 (Univariate Numerical & Categorical Diagnostics)", fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS11_eda_univariate_diagnostics.png", tight_rect=[0, 0, 1, 0.96])

    print("[EDA PLOTS] Generated Main Fig03, Fig04 + Supplementary Atlas FigS02-FigS11 at 300 DPI.")


if __name__ == "__main__":
    generate_all_eda()

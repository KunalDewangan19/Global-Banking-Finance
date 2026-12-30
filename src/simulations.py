"""Dynamic Simulations & Animated GIFs: Historical Evolution, Monte Carlo Stress-Testing, and 3D Surface Rotation."""

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image
import imageio.v2 as imageio

from .config import (
    SEED, TARGETS, TARGET_SHORT, FIG_MAIN_DIR, FIG_SIM_DIR,
    ANIM_DIR, TABLE_DIR, METRICS_DIR, PALETTE, INC_ORD,
)
from .data_audit import load_enriched_dataframe
from .ml_pipeline import fwd_y, inv_y
from .plot_style import apply_pub_style, bold_ticks, bold_ticks_3d, save_pub_fig


def _fig_to_rgb_array(fig):
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[:, :, :3].copy()


def _save_gif(frames, out_path, fps=2.0):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Convert to palette PIL images for crisp small GIF size with smooth color fidelity
    pil_frames = [Image.fromarray(f).quantize(colors=256, method=Image.MEDIANCUT) for f in frames]
    duration_ms = int(1000 / fps)
    pil_frames[0].save(
        out_path, save_all=True, append_images=pil_frames[1:],
        duration=duration_ms, loop=0, optimize=True,
    )


def run_simulations(ctx):
    apply_pub_style()
    _, df_enr = load_enriched_dataframe()
    df_ml = ctx["df_ml"]
    struct_num = ctx["struct_num"]
    pre_tree = ctx["pre_tree"]
    feat_names = ctx["feat_names_out"]
    xgb_t1, xgb_t2 = ctx["fitted_models"]["XGBoost"]
    idx_te = ctx["idx_te"]

    # =========================================================================
    # SIMULATION 1: Animated Global Banking-Macro Evolution (1995-2025)
    # =========================================================================
    print("[SIM 1] Generating Global Banking & Macro Evolution animation (1995-2025)...")
    reg_list = sorted(df_enr["Region Short"].dropna().unique())
    reg_colors = {r: PALETTE[i % len(PALETTE)] for i, r in enumerate(reg_list)}
    years_seq = sorted(df_enr["Year"].unique())

    # Pre-filter plotting ranges & keep track of frame snapshots
    frames_evo = []
    snap_years = [1996, 2008, 2020, 2024]
    snap_data = {}

    for yr in years_seq:
        sub = df_enr[df_enr["Year"] == yr].dropna(
            subset=["Domestic Credit By Banks Percent GDP", "GDP Per Capita Current USD"]
        ).copy()
        sub = sub[(sub["Domestic Credit By Banks Percent GDP"] > 0) & (sub["Domestic Credit By Banks Percent GDP"] < 230)]
        fig, ax = plt.subplots(figsize=(10.6, 6.4), dpi=115)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        bm = sub["Broad Money Percent GDP"].fillna(40.0).clip(10, 220)
        for r in reg_list:
            g = sub[sub["Region Short"] == r]
            if len(g) == 0:
                continue
            bm_g = g["Broad Money Percent GDP"].fillna(40.0).clip(10, 220)
            ax.scatter(
                g["GDP Per Capita Current USD"] / 1000.0,
                g["Domestic Credit By Banks Percent GDP"],
                s=bm_g * 1.45, color=reg_colors[r], alpha=0.72,
                edgecolors="#222222", lw=0.65, label=r,
            )

        # Annotate 3 benchmark economies if present (zero overlap via offset)
        for iso, ox, oy in [("USA", -18, 12), ("JPN", -18, -15), ("IND", 10, 8), ("BRA", 10, -13), ("DEU", -18, 10)]:
            row_c = sub[sub["Country Code"] == iso]
            if len(row_c) == 1:
                x0 = row_c["GDP Per Capita Current USD"].iloc[0] / 1000.0
                y0 = row_c["Domestic Credit By Banks Percent GDP"].iloc[0]
                ax.annotate(iso, (x0, y0), textcoords="offset points", xytext=(ox, oy),
                            fontsize=9.2, fontweight="bold", color="#111111",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.82, ec="#444444", lw=0.5))

        # Shock badge
        shock_txt = ""
        badge_col = "#1B4F72"
        if yr in (2008, 2009):
            shock_txt = "  |  GLOBAL FINANCIAL CRISIS"
            badge_col = "#C0392B"
        elif yr == 2020:
            shock_txt = "  |  COVID-19 PANDEMIC SHOCK"
            badge_col = "#6C3483"
        elif yr in (2022, 2023):
            shock_txt = "  |  GLOBAL TIGHTENING CYCLE"
            badge_col = "#D68910"

        ax.text(0.98, 0.94, f"Year: {yr}{shock_txt}\nn = {len(sub)} economies",
                transform=ax.transAxes, ha="right", va="top", fontsize=11.5, fontweight="bold",
                color=badge_col, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=badge_col, lw=1.8))

        ax.set_xscale("log")
        ax.set_xlim(0.20, 145)
        ax.set_ylim(0, 235)
        ax.set_xlabel("GDP Per Capita (Thousand USD, Log Scale)", fontweight="bold")
        ax.set_ylabel("Domestic Credit By Banks (% GDP)", fontweight="bold")
        ax.set_title("Global Banking Credit Depth vs. Macroeconomic Prosperity (1995-2025)", fontweight="bold")
        ax.legend(loc="upper left", ncol=2, fontsize=8.8, frameon=True, facecolor="white", title="Region (Size = Broad Money %)")
        bold_ticks(ax)
        fig.tight_layout(pad=1.2)
        frames_evo.append(_fig_to_rgb_array(fig))
        if yr in snap_years:
            snap_data[yr] = _fig_to_rgb_array(fig)
        plt.close(fig)

    anim1_path = ANIM_DIR / "Anim01_global_banking_evolution_1995_2025.gif"
    _save_gif(frames_evo, anim1_path, fps=2.0)

    # Save 2x2 Snapshot Grid of Simulation 1
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8))
    for ax, yr in zip(axes.flat, snap_years):
        if yr in snap_data:
            ax.imshow(snap_data[yr])
        ax.axis("off")
        ax.set_title(f"Snapshot: {yr}", fontsize=13.5, fontweight="bold", pad=4)
    fig.suptitle("Simulation 1 Key Frames: Global Banking-Macro Trajectory (1996, 2008 GFC, 2020 COVID-19, 2024)",
                 fontsize=16, fontweight="bold", y=0.99)
    save_pub_fig(fig, FIG_SIM_DIR / "FigS16_sim1_evolution_snapshots.png", tight_rect=[0, 0, 1, 0.96])

    # =========================================================================
    # SIMULATION 2: Monte Carlo Macroeconomic Stress-Test (2,000 draws × 5 Scenarios)
    # =========================================================================
    print("[SIM 2] Running Monte Carlo Macroeconomic Stress-Test (5 policy/crisis scenarios)...")
    rng = np.random.default_rng(SEED)
    # Base cohort: most recent complete year cohort per country (2021-2024)
    recent_df = df_ml[df_ml["Year"] >= 2021].sort_values("Year").drop_duplicates("Country Code", keep="last").reset_index(drop=True)
    X_base_df = recent_df[struct_num + ["Region"]].copy()
    inc_base = recent_df["Income Group"].values

    def _apply_shock(df_in, infl_d=0.0, rate_d=0.0, npl_mult=1.0, gdp_g_d=0.0, bm_mult=1.0, liq_d=0.0, cap_d=0.0, mc_noise=False):
        d = df_in.copy()
        if "Inflation Consumer Prices Percent" in d.columns:
            d["Inflation Consumer Prices Percent"] = d["Inflation Consumer Prices Percent"] + infl_d
        if "Lending Interest Rate Percent" in d.columns:
            d["Lending Interest Rate Percent"] = d["Lending Interest Rate Percent"] + rate_d
        if "Deposit Interest Rate Percent" in d.columns:
            d["Deposit Interest Rate Percent"] = d["Deposit Interest Rate Percent"] + 0.65 * rate_d
        if "Bank Nonperforming Loans Percent" in d.columns:
            d["Bank Nonperforming Loans Percent"] = (d["Bank Nonperforming Loans Percent"] * npl_mult).clip(0, 65)
        if "GDP Growth Annual Percent" in d.columns:
            d["GDP Growth Annual Percent"] = d["GDP Growth Annual Percent"] + gdp_g_d
        if "Broad Money Percent GDP" in d.columns:
            d["Broad Money Percent GDP"] = (d["Broad Money Percent GDP"] * bm_mult).clip(1, 350)
        if "Bank Liquid Reserves Percent" in d.columns:
            d["Bank Liquid Reserves Percent"] = (d["Bank Liquid Reserves Percent"] + liq_d).clip(0.5, 120)
        if "Bank Capital To Assets Percent" in d.columns:
            d["Bank Capital To Assets Percent"] = (d["Bank Capital To Assets Percent"] + cap_d).clip(1, 35)
        if mc_noise:
            for c, sd_frac in [
                ("Inflation Consumer Prices Percent", 0.15),
                ("GDP Growth Annual Percent", 0.15),
                ("Bank Nonperforming Loans Percent", 0.12),
                ("Broad Money Percent GDP", 0.05),
            ]:
                if c in d.columns:
                    col_sd = float(np.nanstd(d[c])) * sd_frac
                    d[c] = d[c] + rng.normal(0, max(col_sd, 0.2), len(d))
        return d

    scenarios = [
        ("S0: Baseline (Recent Equilibrium)", dict(infl_d=0, rate_d=0, npl_mult=1.0, gdp_g_d=0, bm_mult=1.0, liq_d=0, cap_d=0)),
        ("S1: Monetary Tightening (+300 bps)", dict(infl_d=2.0, rate_d=3.0, npl_mult=1.15, gdp_g_d=-1.2, bm_mult=0.95, liq_d=-2.0, cap_d=0)),
        ("S2: Stagflation Shock (+8% CPI)", dict(infl_d=8.0, rate_d=5.0, npl_mult=1.45, gdp_g_d=-3.0, bm_mult=0.88, liq_d=-4.0, cap_d=-0.8)),
        ("S3: Severe Systemic Crisis (GFC-Like)", dict(infl_d=10.0, rate_d=6.5, npl_mult=2.0, gdp_g_d=-6.0, bm_mult=0.78, liq_d=-6.0, cap_d=-2.0)),
        ("S4: Credit & Inclusion Expansion (+15% M2)", dict(infl_d=-0.5, rate_d=-1.0, npl_mult=0.85, gdp_g_d=2.0, bm_mult=1.15, liq_d=2.5, cap_d=1.2)),
    ]

    # Run 200 Monte Carlo replications per scenario across all recent economies (~30k+ synthetic draws!)
    n_mc = 200
    stress_rows = []
    mc_means_t1, mc_means_t2 = {}, {}
    base_pred_t1 = inv_y(xgb_t1.predict(pre_tree.transform(X_base_df)), True)
    base_pred_t2 = inv_y(xgb_t2.predict(pre_tree.transform(X_base_df)), True)

    for s_name, kw in scenarios:
        draws_t1 = np.zeros(n_mc)
        draws_t2 = np.zeros(n_mc)
        for rep in range(n_mc):
            Xs = pre_tree.transform(_apply_shock(X_base_df, mc_noise=(rep > 0), **kw))
            p1 = inv_y(xgb_t1.predict(Xs), True)
            p2 = inv_y(xgb_t2.predict(Xs), True)
            draws_t1[rep] = float(np.mean(p1))
            draws_t2[rep] = float(np.mean(p2))
        mc_means_t1[s_name] = draws_t1
        mc_means_t2[s_name] = draws_t2

        # Deterministic income-stratified impact
        Xs_det = pre_tree.transform(_apply_shock(X_base_df, mc_noise=False, **kw))
        d_p1 = inv_y(xgb_t1.predict(Xs_det), True)
        d_p2 = inv_y(xgb_t2.predict(Xs_det), True)
        stress_rows.append({
            "Scenario": s_name,
            "Cohort": "Global Mean",
            "N Economies": int(len(recent_df)),
            "T1 Mean (% GDP)": round(float(draws_t1.mean()), 2),
            "T1 P05-P95": f"[{np.percentile(draws_t1, 5):.2f}, {np.percentile(draws_t1, 95):.2f}]",
            "T1 Δ vs Base (pp)": round(float(d_p1.mean() - base_pred_t1.mean()), 2),
            "T1 Δ (%)": round(float((d_p1.mean() - base_pred_t1.mean()) / base_pred_t1.mean() * 100.0), 2),
            "T2 Mean (USD)": round(float(draws_t2.mean()), 1),
            "T2 Δ vs Base (USD)": round(float(d_p2.mean() - base_pred_t2.mean()), 1),
            "T2 Δ (%)": round(float((d_p2.mean() - base_pred_t2.mean()) / base_pred_t2.mean() * 100.0), 2),
        })
        for inc in INC_ORD:
            mk = inc_base == inc
            if mk.sum() >= 3:
                stress_rows.append({
                    "Scenario": s_name,
                    "Cohort": inc,
                    "N Economies": int(mk.sum()),
                    "T1 Mean (% GDP)": round(float(d_p1[mk].mean()), 2),
                    "T1 P05-P95": "-",
                    "T1 Δ vs Base (pp)": round(float(d_p1[mk].mean() - base_pred_t1[mk].mean()), 2),
                    "T1 Δ (%)": round(float((d_p1[mk].mean() - base_pred_t1[mk].mean()) / max(base_pred_t1[mk].mean(), 1e-6) * 100.0), 2),
                    "T2 Mean (USD)": round(float(d_p2[mk].mean()), 1),
                    "T2 Δ vs Base (USD)": round(float(d_p2[mk].mean() - base_pred_t2[mk].mean()), 1),
                    "T2 Δ (%)": round(float((d_p2[mk].mean() - base_pred_t2[mk].mean()) / max(base_pred_t2[mk].mean(), 1e-6) * 100.0), 2),
                })

    stress_df = pd.DataFrame(stress_rows)
    stress_df.to_csv(TABLE_DIR / "T10_monte_carlo_stress_test_results.csv", index=False)

    # Animate progressive severity sweep (t = 0 -> 1 interpolating Baseline to Severe Crisis!)
    frames_mc = []
    alphas_s = np.linspace(0.0, 1.0, 22)
    b_t1_dist = base_pred_t1.copy()
    for step_i, a_s in enumerate(alphas_s):
        kw_s = dict(
            infl_d=10.0 * a_s, rate_d=6.5 * a_s, npl_mult=1.0 + 1.0 * a_s,
            gdp_g_d=-6.0 * a_s, bm_mult=1.0 - 0.22 * a_s, liq_d=-6.0 * a_s, cap_d=-2.0 * a_s,
        )
        Xs = pre_tree.transform(_apply_shock(X_base_df, mc_noise=False, **kw_s))
        p1_s = inv_y(xgb_t1.predict(Xs), True)
        p2_s = inv_y(xgb_t2.predict(Xs), True)

        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=110)
        fig.patch.set_facecolor("white")
        axes[0].hist(b_t1_dist, bins=24, range=(0, 180), density=True, color="#1B4F72", alpha=0.38, label=f"Baseline (μ={b_t1_dist.mean():.1f}%)")
        axes[0].hist(p1_s, bins=24, range=(0, 180), density=True, color="#C0392B", alpha=0.62, label=f"Stressed (μ={p1_s.mean():.1f}%)")
        axes[0].axvline(b_t1_dist.mean(), color="#1B4F72", ls="--", lw=2.2)
        axes[0].axvline(p1_s.mean(), color="#C0392B", ls="-", lw=2.4)
        axes[0].set_xlim(0, 180); axes[0].set_ylim(0, 0.032)
        axes[0].set_xlabel("Predicted Bank Credit (% GDP)", fontweight="bold")
        axes[0].set_ylabel("Density", fontweight="bold")
        axes[0].set_title("Bank Credit Depth Distribution Shift", fontweight="bold")
        axes[0].legend(loc="upper right", fontsize=10, frameon=True, facecolor="white")
        bold_ticks(axes[0])

        # Right: Δ% Bar by Income Group
        deltas = []
        for inc in INC_ORD:
            mk = inc_base == inc
            deltas.append((p1_s[mk].mean() - b_t1_dist[mk].mean()) / b_t1_dist[mk].mean() * 100.0 if mk.sum() > 0 else 0.0)
        bars = axes[1].bar(["Low", "Lower-Mid", "Upper-Mid", "High"], deltas, color=PALETTE[:4], edgecolor="#222222")
        for b in bars:
            hv = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, hv - 1.2 if hv < 0 else hv + 0.8,
                         f"{hv:+.1f}%", ha="center", va="top" if hv < 0 else "bottom", fontsize=10.5, fontweight="bold")
        axes[1].axhline(0, color="#111111", lw=1.4)
        axes[1].set_ylim(-30, 8)
        axes[1].set_ylabel("Mean Bank Credit Change vs. Base (%)", fontweight="bold")
        axes[1].set_title("Credit Contraction by Income Regime", fontweight="bold")
        bold_ticks(axes[1])

        fig.suptitle(f"Dynamic Macro Stress-Test Sweep: Severity = {int(a_s*100)}% (ΔCPI=+{10*a_s:.1f}pp, ΔRate=+{6.5*a_s:.1f}pp, NPL×{1+a_s:.2f})",
                     fontsize=13.5, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        frames_mc.append(_fig_to_rgb_array(fig))
        plt.close(fig)

    anim2_path = ANIM_DIR / "Anim02_macro_stress_test_simulation.gif"
    _save_gif(frames_mc, anim2_path, fps=3.0)

    # Static Main Manuscript Figure 11: Monte Carlo Scenario Comparison + Income Impact
    fig, axes = plt.subplots(1, 2, figsize=(16.2, 6.8))
    glob_s = stress_df[stress_df["Cohort"] == "Global Mean"].copy()
    short_s = ["S0: Baseline", "S1: Tightening\n(+300 bps)", "S2: Stagflation\n(+8% CPI)", "S3: Systemic\nCrisis", "S4: M2 Expansion\n(+15% M2)"]
    sc_cols = ["#1B4F72", "#D68910", "#A04000", "#C0392B", "#117A65"]
    for i, (sn, lbl, col) in enumerate(zip([s[0] for s in scenarios], short_s, sc_cols)):
        d1 = mc_means_t1[sn]
        axes[0].hist(d1, bins=18, density=True, alpha=0.45, color=col, edgecolor="white",
                     label=f"{lbl.replace(chr(10),' ')} (μ={d1.mean():.1f}%)")
        axes[0].axvline(d1.mean(), color=col, lw=2.2, ls="--")
    axes[0].set_xlabel("Global Mean Predicted Bank Credit (% GDP)", fontweight="bold")
    axes[0].set_ylabel("Monte Carlo Density (n = 200 draws/scenario)", fontweight="bold")
    axes[0].set_title("(a) Monte Carlo Global Credit Depth Distributions", fontweight="bold")
    axes[0].legend(loc="upper left", fontsize=9.6, frameon=True, facecolor="white")
    bold_ticks(axes[0])

    # Right: Grouped Heatmap of % Change in Bank Credit across Scenarios × Income Groups
    piv_st = stress_df[stress_df["Cohort"].isin(INC_ORD)].pivot(index="Cohort", columns="Scenario", values="T1 Δ (%)")
    piv_st = piv_st.reindex(index=INC_ORD, columns=[s[0] for s in scenarios])
    piv_st.columns = short_s
    sns.heatmap(piv_st, annot=True, fmt="+.1f", cmap="RdYlGn", center=0, vmin=-25, vmax=15,
                linewidths=1.0, linecolor="white",
                cbar_kws={"label": "Bank Credit Change vs. Baseline (%)"},
                annot_kws={"size": 11.8, "weight": "bold"}, ax=axes[1])
    axes[1].set_xlabel("Macroeconomic Stress Scenario", fontweight="bold")
    axes[1].set_ylabel("Income Group", fontweight="bold")
    axes[1].set_title("(b) Credit Depth Sensitivity Matrix (% Δ vs. Baseline)", fontweight="bold")
    bold_ticks(axes[1], x_rot=0, y_rot=0)

    fig.suptitle("XGBoost Monte Carlo Macroeconomic Stress-Test and Policy Simulation (200 Replications/Scenario)",
                 fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig11_monte_carlo_stress_test.png", tight_rect=[0, 0, 1, 0.94])

    # =========================================================================
    # SIMULATION 3: Rotating 3D ML Partial-Dependence Response Surface Animation
    # =========================================================================
    print("[SIM 3] Generating rotating 3D PDP response surface animation...")
    bm_grid = np.linspace(15, 160, 22)
    atm_grid = np.linspace(5, 120, 22)
    BM, ATM = np.meshgrid(bm_grid, atm_grid)
    # Build synthetic grid from median baseline economy
    med_row = pd.DataFrame([X_base_df.median(numeric_only=True).to_dict()])
    med_row["Region"] = X_base_df["Region"].mode().iloc[0]
    Z_surf = np.zeros_like(BM)
    batch_rows = pd.concat([med_row] * BM.size, ignore_index=True)
    batch_rows["Broad Money Percent GDP"] = BM.ravel()
    batch_rows["ATMs Per 100k Adults"] = ATM.ravel()
    X_batch = pre_tree.transform(batch_rows)
    Z_surf = inv_y(xgb_t1.predict(X_batch), True).reshape(BM.shape)

    frames_3d = []
    azims = np.linspace(25, 385, 36, endpoint=False)
    for az in azims:
        fig = plt.figure(figsize=(8.6, 6.4), dpi=110)
        fig.patch.set_facecolor("white")
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor("white")
        sf = ax.plot_surface(BM, ATM, Z_surf, cmap="viridis", alpha=0.92, edgecolor="#333333", lw=0.25)
        ax.view_init(elev=26, azim=az)
        ax.set_xlabel("Broad Money (% GDP)", labelpad=10, fontweight="bold")
        ax.set_ylabel("ATMs / 100k Adults", labelpad=10, fontweight="bold")
        ax.set_zlabel("Pred. Bank Credit (% GDP)", labelpad=10, fontweight="bold")
        ax.set_title("3D XGBoost Response Surface: Broad Money × ATMs → Bank Credit", fontsize=13, fontweight="bold", pad=12)
        bold_ticks_3d(ax)
        fig.tight_layout(pad=0.8)
        frames_3d.append(_fig_to_rgb_array(fig))
        plt.close(fig)

    anim3_path = ANIM_DIR / "Anim03_3d_pdp_response_surface_rotation.gif"
    _save_gif(frames_3d, anim3_path, fps=8.0)

    # Static 2-view snapshot of 3D PDP surface for Supplementary Material
    fig = plt.figure(figsize=(15.5, 6.8))
    for i, (el, az, lbl) in enumerate([(26, 38, "(a) Azimuth 38°"), (26, 138, "(b) Azimuth 138°")], 1):
        ax = fig.add_subplot(1, 2, i, projection="3d")
        sf = ax.plot_surface(BM, ATM, Z_surf, cmap="viridis", alpha=0.92, edgecolor="#333333", lw=0.25)
        fig.colorbar(sf, ax=ax, shrink=0.60, pad=0.12, label="Pred. Bank Credit (% GDP)")
        ax.view_init(elev=el, azim=az)
        ax.set_xlabel("Broad Money (% GDP)", labelpad=10)
        ax.set_ylabel("ATMs / 100k Adults", labelpad=10)
        ax.set_zlabel("Bank Credit (% GDP)", labelpad=10)
        ax.set_title(lbl, fontsize=13.5, fontweight="bold", pad=8)
        bold_ticks_3d(ax)
    fig.suptitle("3D Partial-Dependence Response Surface: Broad Money × ATM Density → Bank Credit",
                 fontsize=16, fontweight="bold", y=0.99)
    save_pub_fig(fig, FIG_SIM_DIR / "FigS17_sim3_3d_pdp_snapshots.png", tight_rect=[0, 0, 1, 0.94])

    sim_meta = {
        "anim1": str(anim1_path.name),
        "anim2": str(anim2_path.name),
        "anim3": str(anim3_path.name),
        "n_recent_economies": int(len(recent_df)),
        "mc_draws_per_scenario": n_mc,
        "global_scenarios": glob_s.to_dict(orient="records"),
    }
    with open(METRICS_DIR / "simulation_summary.json", "w", encoding="utf-8") as f:
        json.dump(sim_meta, f, indent=2)
    print("[SIMULATIONS] Generated 3 GIF animations + stress-test tables + static snapshot plates!")
    return sim_meta

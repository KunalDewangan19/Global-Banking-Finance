"""Q1-Grade Leakage-Audited Multi-Output ML, Validation, Ablation, Conformal & Statistical Suite."""

import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera, durbin_watson

from sklearn.model_selection import (
    train_test_split, KFold, GroupKFold, RandomizedSearchCV
)
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from .config import (
    SEED, TARGETS, TARGET_SHORT, LEAK_FEATURES, CAT_FEATURES_STRUCT,
    IDENTITY_COLS, FEAT_SHORT, FIG_MAIN_DIR, FIG_EDA_DIR, TABLE_DIR,
    METRICS_DIR, MODEL_COLORS, MODEL_PANEL_COLORS, PALETTE, INC_ORD,
)
from .data_audit import load_enriched_dataframe
from .plot_style import apply_pub_style, bold_ticks, save_pub_fig


def safe_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true) < 1.0, np.nan, np.abs(y_true))
    return float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100.0)


def safe_smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom < 1e-6, np.nan, denom)
    return float(np.nanmean(np.abs(y_true - y_pred) / denom) * 100.0)


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r2 = float(r2_score(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mape = safe_mape(y_true, y_pred)
    smape = safe_smape(y_true, y_pred)
    return {"R2": r2, "MAE": mae, "MSE": mse, "RMSE": rmse, "MAPE": mape, "sMAPE": smape}


def bootstrap_ci_r2_rmse(y_true, y_pred, n_boot=600, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    r2s, rmses = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        r2s[b] = r2_score(y_true[idx], y_pred[idx])
        rmses[b] = np.sqrt(mean_squared_error(y_true[idx], y_pred[idx]))
    return {
        "R2_lo": float(np.percentile(r2s, 2.5)),
        "R2_hi": float(np.percentile(r2s, 97.5)),
        "RMSE_lo": float(np.percentile(rmses, 2.5)),
        "RMSE_hi": float(np.percentile(rmses, 97.5)),
    }


def diebold_mariano_test(e1, e2, h=1, power=2):
    """Diebold-Mariano test with Harvey-Leybourne-Newbold finite-sample adjustment."""
    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    d_bar = np.mean(d)
    gamma0 = np.var(d, ddof=0)
    acov_sum = 0.0
    for lag in range(1, h):
        acov = np.cov(d[lag:], d[:-lag], ddof=0)[0, 1]
        acov_sum += 2.0 * acov
    v_d = (gamma0 + acov_sum) / n
    if v_d <= 1e-18:
        return 0.0, 1.0
    dm_stat = d_bar / np.sqrt(v_d)
    hln_factor = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm_stat * hln_factor
    pval = 2.0 * (1.0 - stats.t.cdf(np.abs(dm_hln), df=max(n - 1, 1)))
    return float(dm_hln), float(pval)


def fwd_y(y, use_log=True):
    """Signed-safe log1p transform preserving negative values if present."""
    y = np.asarray(y, dtype=float)
    if not use_log:
        return y.copy()
    return np.sign(y) * np.log1p(np.abs(y))


def inv_y(yp, use_log=True):
    yp = np.asarray(yp, dtype=float)
    if not use_log:
        return yp.copy()
    yp_clip = np.clip(yp, -18.0, 18.0)
    return np.sign(yp_clip) * np.expm1(np.abs(yp_clip))


def winkler_score(y_true, lo, hi, alpha=0.10):
    width = hi - lo
    below = np.where(y_true < lo, (2.0 / alpha) * (lo - y_true), 0.0)
    above = np.where(y_true > hi, (2.0 / alpha) * (y_true - hi), 0.0)
    return float(np.mean(width + below + above))


def make_preprocessor(num_cols, cat_cols, scale_num=False, imputer="median"):
    if imputer == "median":
        imp = SimpleImputer(strategy="median")
    elif imputer == "knn":
        imp = KNNImputer(n_neighbors=5, weights="distance")
    elif imputer == "iterative":
        imp = IterativeImputer(random_state=SEED, max_iter=10)
    else:
        imp = SimpleImputer(strategy="median")

    if scale_num:
        num_pipe = Pipeline([("imp", imp), ("sc", StandardScaler())])
    else:
        num_pipe = Pipeline([("imp", imp)])

    transformers = [("num", num_pipe, num_cols)]
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )
    return ColumnTransformer(transformers, remainder="drop")


def get_feature_names(pre, num_cols, cat_cols):
    names = [FEAT_SHORT.get(c, c) for c in num_cols]
    if cat_cols:
        ohe = pre.named_transformers_["cat"]
        for c, cats in zip(cat_cols, ohe.categories_):
            for val in cats:
                short_v = str(val).replace("Middle East, North Africa, Afghanistan & Pakistan", "MENA & Pak.")
                names.append(f"{c}: {short_v}")
    return names


def build_base_model(name, params=None):
    params = params or {}
    if name == "Ridge":
        return Ridge(**{"alpha": 10.0, **params})
    elif name == "Random Forest":
        return RandomForestRegressor(
            **{
                "n_estimators": 220, "max_depth": 22, "min_samples_split": 2,
                "min_samples_leaf": 1, "max_features": 0.75, "random_state": SEED, "n_jobs": -1,
                **params,
            }
        )
    elif name == "Extra Trees":
        return ExtraTreesRegressor(
            **{
                "n_estimators": 260, "max_depth": 24, "min_samples_split": 2,
                "min_samples_leaf": 1, "max_features": 0.85, "bootstrap": False,
                "random_state": SEED, "n_jobs": -1,
                **params,
            }
        )
    elif name == "XGBoost":
        return XGBRegressor(
            **{
                "n_estimators": 350, "max_depth": 6, "learning_rate": 0.05,
                "subsample": 0.85, "colsample_bytree": 0.80, "min_child_weight": 2.0,
                "reg_alpha": 0.1, "reg_lambda": 2.0, "objective": "reg:squarederror",
                "random_state": SEED, "n_jobs": -1, "verbosity": 0,
                **params,
            }
        )
    elif name == "LightGBM":
        return LGBMRegressor(
            **{
                "n_estimators": 350, "max_depth": 8, "num_leaves": 48,
                "learning_rate": 0.05, "subsample": 0.85, "subsample_freq": 1,
                "colsample_bytree": 0.80, "min_child_samples": 18,
                "reg_alpha": 0.1, "reg_lambda": 2.0, "objective": "regression",
                "random_state": SEED, "verbose": -1, "n_jobs": -1,
                **params,
            }
        )
    elif name == "CatBoost":
        return CatBoostRegressor(
            **{
                "iterations": 350, "depth": 7, "learning_rate": 0.06,
                "l2_leaf_reg": 3.0, "random_seed": SEED, "verbose": 0, "thread_count": 4,
                **params,
            }
        )
    elif name == "MLP":
        return MLPRegressor(
            **{
                "hidden_layer_sizes": (128, 64), "activation": "relu",
                "solver": "adam", "alpha": 1e-3, "learning_rate_init": 1e-3,
                "max_iter": 350, "early_stopping": True, "validation_fraction": 0.12,
                "n_iter_no_change": 15, "random_state": SEED,
                **params,
            }
        )
    raise ValueError(f"Unknown model: {name}")


ALL_MODELS = ["Ridge", "Random Forest", "Extra Trees", "XGBoost", "LightGBM", "CatBoost", "MLP"]
TOP_MODELS = ["XGBoost", "LightGBM", "Extra Trees", "CatBoost"]
NEEDS_SCALE = {"Ridge", "MLP"}


def run_hyperparameter_tuning(X_tr_df, Y_tr_raw, num_cols, cat_cols, groups_tr):
    """Run leak-free 3-fold GroupKFold hyperparameter search for the 4 top ensembles."""
    print("[HPO] Running leak-free 3-fold GroupKFold hyperparameter tuning...")
    gkf3 = GroupKFold(n_splits=3)
    pre = make_preprocessor(num_cols, cat_cols, scale_num=False)
    X_tr = pre.fit_transform(X_tr_df)

    # Search spaces (compact, high-signal, reproducible)
    spaces = {
        "XGBoost": {
            "n_estimators": [250, 350, 450],
            "max_depth": [5, 6, 8],
            "learning_rate": [0.03, 0.05, 0.08],
            "subsample": [0.80, 0.90],
            "colsample_bytree": [0.70, 0.85],
            "reg_lambda": [1.0, 3.0, 5.0],
        },
        "LightGBM": {
            "n_estimators": [250, 350, 450],
            "num_leaves": [31, 48, 63],
            "max_depth": [6, 8, 12],
            "learning_rate": [0.03, 0.05, 0.08],
            "min_child_samples": [12, 20, 30],
            "reg_lambda": [1.0, 3.0],
        },
        "Extra Trees": {
            "n_estimators": [200, 300],
            "max_depth": [18, 24, None],
            "min_samples_leaf": [1, 2],
            "max_features": [0.7, 0.85, 1.0],
        },
        "CatBoost": {
            "iterations": [300, 420],
            "depth": [6, 7],
            "learning_rate": [0.05, 0.08],
            "l2_leaf_reg": [2.0, 5.0],
        },
    }

    best_params = {}
    hpo_rows = []
    for m_name, grid in spaces.items():
        base = build_base_model(m_name)
        rs = RandomizedSearchCV(
            estimator=base,
            param_distributions=grid,
            n_iter=8,
            scoring="r2",
            cv=gkf3,
            random_state=SEED,
            n_jobs=1 if m_name in ("CatBoost",) else -1,
        )
        # Tune on average log-transformed target 1 (primary banking depth)
        y_tune = fwd_y(Y_tr_raw[:, 0], use_log=True)
        rs.fit(X_tr, y_tune, groups=groups_tr)
        best_params[m_name] = rs.best_params_
        for k, v in rs.best_params_.items():
            hpo_rows.append({
                "Model": m_name, "Parameter": k,
                "Search Space": str(grid[k]),
                "Selected Value": str(v),
                "Inner GroupKFold R2 (log T1)": round(float(rs.best_score_), 4),
            })
        print(f"  {m_name:<12} best GroupKFold R² (log T1) = {rs.best_score_:.4f} | params = {rs.best_params_}")

    hpo_df = pd.DataFrame(hpo_rows)
    hpo_df.to_csv(TABLE_DIR / "TS05_hyperparameter_search_and_selection.csv", index=False)
    return best_params


def run_leakage_ablation(df_ml, raw_cols, struct_num, best_params):
    """Quantify R² inflation caused by proxy leakage, entity codes, and random panel splits."""
    print("[ABLATION] Running proxy-leakage and panel-split ablation study...")
    ablation_configs = [
        ("A1: Raw Unaudited (All 5,198 + Proxies + IDs)", "raw_orig", False, False, False, False),
        ("A2: Drop Credit Proxies Only (5,198)", "no_credit_proxy", False, False, False, False),
        ("A3: Drop GDP/Income Proxies Only (5,198)", "no_gdp_proxy", False, False, False, False),
        ("A4: Drop All Proxies, Keep ID (5,198)", "no_proxies_keep_id", False, False, False, False),
        ("A5: Leak-Free Unscreened (5,198, Raw Y)", "struct", False, False, False, False),
        ("A6: Leak-Free Screened (5,167, Raw Y)", "struct", False, False, False, True),
        ("A7: Leak-Free Screened (5,167, log1p Y)", "struct", True, False, False, True),
        ("A8: Leak-Free Screened (GroupKF Country)", "struct", True, True, False, True),
        ("A9: Leak-Free Screened (Temporal 2020-2025)", "struct", True, False, True, True),
    ]
    rows = []
    for label, mode, use_log, is_group, is_temp, do_screen in ablation_configs:
        df_sub = df_ml.copy()
        if do_screen:
            df_sub = df_sub[
                (df_sub["Domestic Credit By Banks Percent GDP"] <= 350.0)
                & (df_sub["Broad Money Percent GDP"].isna() | (df_sub["Broad Money Percent GDP"] <= 500.0))
            ].copy().reset_index(drop=True)
            df_sub.loc[df_sub["Bank Capital To Assets Percent"] > 100.0, "Bank Capital To Assets Percent"] = np.nan
        if mode == "raw_orig":
            f_num = [c for c in raw_cols if c not in TARGETS + ["Domestic Credit Financial Sector Percent GDP", "Country Name", "Country Code", "Region", "Income Level"]]
            for cc in ["Country Name", "Country Code", "Region", "Income Level"]:
                df_sub[cc] = df_sub[cc].astype("category").cat.codes
            f_num = f_num + ["Country Name", "Country Code", "Region", "Income Level"]
            f_cat = []
        elif mode == "no_credit_proxy":
            f_num = [c for c in raw_cols if c not in TARGETS + ["Domestic Credit Financial Sector Percent GDP", "Domestic Credit Private Sector Percent GDP", "Country Name", "Country Code", "Region", "Income Level"]]
            for cc in ["Country Name", "Country Code", "Region", "Income Level"]:
                df_sub[cc] = df_sub[cc].astype("category").cat.codes
            f_num = f_num + ["Country Name", "Country Code", "Region", "Income Level"]
            f_cat = []
        elif mode == "no_gdp_proxy":
            f_num = [c for c in raw_cols if c not in TARGETS + ["Domestic Credit Financial Sector Percent GDP", "GDP Current USD", "Country Name", "Country Code", "Region", "Income Level"]]
            for cc in ["Country Name", "Country Code", "Region"]:
                df_sub[cc] = df_sub[cc].astype("category").cat.codes
            f_num = f_num + ["Country Name", "Country Code", "Region"]
            f_cat = []
        elif mode == "no_proxies_keep_id":
            df_sub["CountryID"] = df_sub["Country Code"].astype("category").cat.codes
            f_num = struct_num + ["CountryID"]
            f_cat = CAT_FEATURES_STRUCT
        else:
            f_num = struct_num
            f_cat = CAT_FEATURES_STRUCT

        X = df_sub[f_num + f_cat]
        Y = df_sub[TARGETS].values
        Y_u = np.column_stack([fwd_y(Y[:, 0], use_log), fwd_y(Y[:, 1], use_log)])
        pre = make_preprocessor(f_num, f_cat, scale_num=False)

        if is_temp:
            tr_idx = np.where(df_sub["Year"].values <= 2019)[0]
            va_idx = np.where(df_sub["Year"].values >= 2020)[0]
            splits = [(tr_idx, va_idx)]
        elif is_group:
            splits = list(GroupKFold(n_splits=5).split(X, Y_u, groups=df_sub["Country Code"].values))
        else:
            splits = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X))

        for m_name in ["XGBoost", "LightGBM", "Extra Trees"]:
            r2_0, r2_1, rmse_0, rmse_1 = [], [], [], []
            for tr_i, va_i in splits:
                Xtr = pre.fit_transform(X.iloc[tr_i])
                Xva = pre.transform(X.iloc[va_i])
                for oi, rl, rml in [(0, r2_0, rmse_0), (1, r2_1, rmse_1)]:
                    mdl = build_base_model(m_name, best_params.get(m_name))
                    mdl.fit(Xtr, Y_u[tr_i, oi])
                    p = inv_y(mdl.predict(Xva), use_log)
                    rl.append(r2_score(Y[va_i, oi], p))
                    rml.append(np.sqrt(mean_squared_error(Y[va_i, oi], p)))
            rows.append({
                "Ablation Track": label,
                "Model": m_name,
                "T1 Mean R2": round(float(np.mean(r2_0)), 4),
                "T1 SD R2": round(float(np.std(r2_0)), 4),
                "T1 RMSE (% GDP)": round(float(np.mean(rmse_0)), 2),
                "T2 Mean R2": round(float(np.mean(r2_1)), 4),
                "T2 SD R2": round(float(np.std(r2_1)), 4),
                "T2 RMSE (USD)": round(float(np.mean(rmse_1)), 1),
            })

    ab_df = pd.DataFrame(rows)
    ab_df.to_csv(TABLE_DIR / "T02_leakage_and_split_ablation.csv", index=False)
    print(ab_df.to_string(index=False))
    return ab_df


def run_lagged_panel_experiment(raw, struct_num, best_params):
    """Build 1-year panel-lagged predictors (t-1 -> t) to remove contemporaneous endogeneity."""
    print("[LAGGED] Running 1-year panel-lagged forecasting experiment (t-1 -> t)...")
    df_l = raw.sort_values(["Country Code", "Year"]).copy()
    lag_feats = [c for c in struct_num if c != "Year"]
    lag_cols = []
    for c in lag_feats:
        new_c = f"{c} Lag1"
        df_l[new_c] = df_l.groupby("Country Code")[c].shift(1)
        lag_cols.append(new_c)
    # Construct autoregressive lagged targets strictly within consecutive country-year pairs
    df_l["YearDiff"] = df_l.groupby("Country Code")["Year"].diff()
    df_l["T1 Lag1"] = df_l.groupby("Country Code")[TARGETS[0]].shift(1)
    df_l["T2 Lag1"] = df_l.groupby("Country Code")[TARGETS[1]].shift(1)
    df_l = df_l[(df_l["YearDiff"] == 1) & df_l[TARGETS[0]].notna() & df_l[TARGETS[1]].notna()].copy().reset_index(drop=True)

    rows = []
    for feat_set_lbl, f_num in [
        ("Exogenous Lagged (t-1 -> t)", ["Year"] + lag_cols),
        ("AR(1) + Exogenous Lagged (t-1 -> t)", ["Year", "T1 Lag1", "T2 Lag1"] + lag_cols),
    ]:
        X = df_l[f_num + CAT_FEATURES_STRUCT]
        Y = df_l[TARGETS].values
        Y_u = np.column_stack([fwd_y(Y[:, 0], True), fwd_y(Y[:, 1], True)])
        tr_mask = df_l["Year"].values <= 2019
        va_mask = df_l["Year"].values >= 2020
        tr_i, va_i = np.where(tr_mask)[0], np.where(va_mask)[0]
        pre = make_preprocessor(f_num, CAT_FEATURES_STRUCT, scale_num=False)
        Xtr, Xva = pre.fit_transform(X.iloc[tr_i]), pre.transform(X.iloc[va_i])
        for m_name in TOP_MODELS:
            res = {"Feature Set": feat_set_lbl, "Model": m_name,
                   "N Train": int(len(tr_i)), "N Test (2020-2025)": int(len(va_i))}
            for oi, t_lbl in [(0, "T1"), (1, "T2")]:
                mdl = build_base_model(m_name, best_params.get(m_name))
                mdl.fit(Xtr, Y_u[tr_i, oi])
                p = inv_y(mdl.predict(Xva), True)
                met = compute_metrics(Y[va_i, oi], p)
                res[f"{t_lbl} R2"] = round(met["R2"], 4)
                res[f"{t_lbl} RMSE"] = round(met["RMSE"], 2)
                res[f"{t_lbl} MAE"] = round(met["MAE"], 2)
                res[f"{t_lbl} MAPE (%)"] = round(met["MAPE"], 2)
            rows.append(res)

    lag_df = pd.DataFrame(rows)
    lag_df.to_csv(TABLE_DIR / "T05_lagged_temporal_forecasting.csv", index=False)
    print(lag_df.to_string(index=False))
    return lag_df


def run_imputation_sensitivity(df_ml, struct_num, best_params):
    """Test sensitivity of XGBoost & Extra Trees across Median, KNN, Iterative, and Complete-Case."""
    print("[IMPUTATION] Running imputation sensitivity analysis...")
    rows = []
    # Core high-coverage numeric subset for complete-case check (>80% observed)
    core_num = [c for c in struct_num if df_ml[c].isna().mean() < 0.20]

    for imp_lbl, f_num, imp_key, df_use in [
        ("Median Imputation (Full Features)", struct_num, "median", df_ml),
        ("KNN Imputation (k=5, Full Features)", struct_num, "knn", df_ml),
        ("Iterative BayesRidge (Full Features)", struct_num, "iterative", df_ml),
        ("Complete-Case (>80% Coverage Core)", core_num, "median", df_ml.dropna(subset=core_num).reset_index(drop=True)),
    ]:
        X = df_use[f_num + CAT_FEATURES_STRUCT]
        Y = df_use[TARGETS].values
        Y_u = np.column_stack([fwd_y(Y[:, 0], True), fwd_y(Y[:, 1], True)])
        tr_i, va_i = train_test_split(np.arange(len(df_use)), test_size=0.20, random_state=SEED)
        pre = make_preprocessor(f_num, CAT_FEATURES_STRUCT, scale_num=False, imputer=imp_key)
        Xtr, Xva = pre.fit_transform(X.iloc[tr_i]), pre.transform(X.iloc[va_i])
        for m_name in ["XGBoost", "Extra Trees"]:
            row = {"Imputation Strategy": imp_lbl, "Model": m_name, "N Rows": int(len(df_use)), "N Features": int(len(f_num))}
            for oi, t_lbl in [(0, "T1"), (1, "T2")]:
                mdl = build_base_model(m_name, best_params.get(m_name))
                mdl.fit(Xtr, Y_u[tr_i, oi])
                p = inv_y(mdl.predict(Xva), True)
                met = compute_metrics(Y[va_i, oi], p)
                row[f"{t_lbl} R2"] = round(met["R2"], 4)
                row[f"{t_lbl} RMSE"] = round(met["RMSE"], 2)
                row[f"{t_lbl} MAE"] = round(met["MAE"], 2)
            rows.append(row)

    imp_df = pd.DataFrame(rows)
    imp_df.to_csv(TABLE_DIR / "TS06_imputation_sensitivity.csv", index=False)
    print(imp_df.to_string(index=False))
    return imp_df


def run_ml_pipeline():
    apply_pub_style()
    raw, df_enr = load_enriched_dataframe()
    raw_cols = list(raw.columns)

    # Strictly leak-free structural numerical predictors (exclude Targets, Proxies, Entity IDs, Spread identity check below)
    struct_num = [
        c for c in raw_cols
        if c not in TARGETS + LEAK_FEATURES + CAT_FEATURES_STRUCT + IDENTITY_COLS
    ]
    print(f"[ML PIPELINE] Structural leak-free numeric predictors ({len(struct_num)}): {struct_num}")

    # Screen ONLY documented WDI currency-redenomination / unit-scaling anomalies (31 rows: Syria 1995-2011, Sierra Leone 2001-2014)
    # and mask Jordan 2015 Bank Capital 266.55% unit artifact; retain all genuine crises (Iceland 2006, Greece 2011, etc.)
    df_ml_raw = df_enr.dropna(subset=TARGETS).copy().reset_index(drop=True)
    n_raw_complete = len(df_ml_raw)
    screen_mask = (
        (df_ml_raw["Domestic Credit By Banks Percent GDP"] <= 350.0)
        & (df_ml_raw["Broad Money Percent GDP"].isna() | (df_ml_raw["Broad Money Percent GDP"] <= 500.0))
    )
    df_ml = df_ml_raw[screen_mask].copy().reset_index(drop=True)
    n_cap_masked = int((df_ml["Bank Capital To Assets Percent"] > 100.0).sum())
    df_ml.loc[df_ml["Bank Capital To Assets Percent"] > 100.0, "Bank Capital To Assets Percent"] = np.nan
    n_screened_removed = int(n_raw_complete - len(df_ml))
    print(f"[ML PIPELINE] Complete targets: {n_raw_complete:,} | Screened redenom artifacts: -{n_screened_removed} | Capital>100% masked: {n_cap_masked} | Primary N = {len(df_ml):,}")

    Y_raw = df_ml[TARGETS].values
    Y_log = np.column_stack([fwd_y(Y_raw[:, 0], True), fwd_y(Y_raw[:, 1], True)])
    X_df = df_ml[struct_num + CAT_FEATURES_STRUCT].copy()
    groups_all = df_ml["Country Code"].values
    years_all = df_ml["Year"].values

    # Primary Hold-Out Split (80/20 random stratified by Income Group)
    strat_col = df_ml["Income Group"].fillna("Unclassified").values
    idx_tr, idx_te = train_test_split(
        np.arange(len(df_ml)), test_size=0.20, random_state=SEED, stratify=strat_col
    )

    # Step 1: Hyperparameter Tuning (leak-free inner GroupKFold on train split)
    best_params = run_hyperparameter_tuning(
        X_df.iloc[idx_tr], Y_raw[idx_tr], struct_num, CAT_FEATURES_STRUCT, groups_all[idx_tr]
    )

    # Step 2: Fit All 7 Models on Primary Hold-Out (log1p targets -> inverse transform!)
    pre_tree = make_preprocessor(struct_num, CAT_FEATURES_STRUCT, scale_num=False)
    pre_scaled = make_preprocessor(struct_num, CAT_FEATURES_STRUCT, scale_num=True)
    X_tr_t = pre_tree.fit_transform(X_df.iloc[idx_tr])
    X_te_t = pre_tree.transform(X_df.iloc[idx_te])
    X_tr_s = pre_scaled.fit_transform(X_df.iloc[idx_tr])
    X_te_s = pre_scaled.transform(X_df.iloc[idx_te])
    feat_names_out = get_feature_names(pre_tree, struct_num, CAT_FEATURES_STRUCT)

    fitted_models = {}
    holdout_rows = []
    holdout_preds = {}
    for m_name in ALL_MODELS:
        Xtr_u = X_tr_s if m_name in NEEDS_SCALE else X_tr_t
        Xte_u = X_te_s if m_name in NEEDS_SCALE else X_te_t
        mdl_t1 = build_base_model(m_name, best_params.get(m_name))
        mdl_t2 = build_base_model(m_name, best_params.get(m_name))
        mdl_t1.fit(Xtr_u, Y_log[idx_tr, 0])
        mdl_t2.fit(Xtr_u, Y_log[idx_tr, 1])
        fitted_models[m_name] = (mdl_t1, mdl_t2)

        p_tr = np.column_stack([inv_y(mdl_t1.predict(Xtr_u), True), inv_y(mdl_t2.predict(Xtr_u), True)])
        p_te = np.column_stack([inv_y(mdl_t1.predict(Xte_u), True), inv_y(mdl_t2.predict(Xte_u), True)])
        holdout_preds[m_name] = {"pred_tr": p_tr, "pred_te": p_te}

        for split_lbl, yt_mat, yp_mat in [("Train", Y_raw[idx_tr], p_tr), ("Test", Y_raw[idx_te], p_te)]:
            for oi, t_name in enumerate(TARGETS):
                met = compute_metrics(yt_mat[:, oi], yp_mat[:, oi])
                ci = bootstrap_ci_r2_rmse(yt_mat[:, oi], yp_mat[:, oi], n_boot=500) if split_lbl == "Test" else {}
                holdout_rows.append({
                    "Model": m_name,
                    "Output": TARGET_SHORT[t_name],
                    "Split": split_lbl,
                    "R2": round(met["R2"], 4),
                    "R2 CI Low": round(ci.get("R2_lo", np.nan), 4) if ci else np.nan,
                    "R2 CI High": round(ci.get("R2_hi", np.nan), 4) if ci else np.nan,
                    "MAE": round(met["MAE"], 2),
                    "MSE": round(met["MSE"], 2),
                    "RMSE": round(met["RMSE"], 2),
                    "MAPE (%)": round(met["MAPE"], 2),
                    "sMAPE (%)": round(met["sMAPE"], 2),
                })

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(TABLE_DIR / "T03_holdout_benchmark_7models.csv", index=False)
    print("\n=== PRIMARY LEAK-FREE HOLD-OUT BENCHMARK (7 MODELS, log1p TARGET) ===")
    print(holdout_df[holdout_df["Split"] == "Test"].to_string(index=False))

    # Plot 2x2 Four-Color Train/Test Prediction Plots for Top 4 Models
    for m_name in TOP_MODELS:
        cols4 = MODEL_PANEL_COLORS[m_name]
        fig, axes = plt.subplots(2, 2, figsize=(14.8, 11.4))
        p_tr = holdout_preds[m_name]["pred_tr"]
        p_te = holdout_preds[m_name]["pred_te"]
        panels = [
            (0, 0, 0, "Train", Y_raw[idx_tr, 0], p_tr[:, 0], cols4[0]),
            (0, 1, 0, "Test",  Y_raw[idx_te, 0], p_te[:, 0], cols4[1]),
            (1, 0, 1, "Train", Y_raw[idx_tr, 1], p_tr[:, 1], cols4[2]),
            (1, 1, 1, "Test",  Y_raw[idx_te, 1], p_te[:, 1], cols4[3]),
        ]
        for r_i, c_i, oi, sp_lbl, yt, yp, col in panels:
            ax = axes[r_i, c_i]
            met = compute_metrics(yt, yp)
            ax.scatter(yt, yp, color=col, alpha=0.52, s=22, edgecolors="white", lw=0.25)
            lo = min(yt.min(), yp.min()); hi = max(yt.max(), yp.max())
            ax.plot([lo, hi], [lo, hi], color="#111111", ls="--", lw=2.2, label="Ideal Fit (y = x)")
            txt = (
                f"R²    = {met['R2']:.4f} ({met['R2']*100:.2f}%)\n"
                f"MAE   = {met['MAE']:,.2f}\n"
                f"MSE   = {met['MSE']:,.1f}\n"
                f"RMSE  = {met['RMSE']:,.2f}\n"
                f"MAPE  = {met['MAPE']:.2f}%"
            )
            ax.text(0.03, 0.96, txt, transform=ax.transAxes, ha="left", va="top",
                    fontsize=10.2, fontweight="bold", family="monospace",
                    bbox=dict(boxstyle="round,pad=0.38", fc="white", ec=col, lw=1.8, alpha=0.96))
            sh = TARGET_SHORT[TARGETS[oi]]
            ax.set_xlabel(f"Actual {sh}", fontweight="bold")
            ax.set_ylabel(f"Predicted {sh}", fontweight="bold")
            ax.set_title(f"{m_name} — {sh} ({sp_lbl})", fontweight="bold", color=col)
            ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=10.5)
            bold_ticks(ax)
        fig.suptitle(f"{m_name} Leak-Free Multi-Output Regression Predictions (log1p-Stabilized)",
                     fontsize=16.8, fontweight="bold", y=0.995)
        fname = f"FigS12_pred_{m_name.replace(' ', '_')}.png" if m_name != "Extra Trees" else "Fig06_pred_ExtraTrees_primary.png"
        save_pub_fig(fig, (FIG_MAIN_DIR if m_name == "Extra Trees" else FIG_EDA_DIR) / fname, tight_rect=[0, 0, 1, 0.96])

    # Step 3: Leakage & Split Ablation Study (passes UNSCREENED df_ml_raw so A1-A5 show raw vs screened impact!)
    ab_df = run_leakage_ablation(df_ml_raw, raw_cols, struct_num, best_params)

    # Step 4: Cross-Validation Suite (5-Fold, 10-Fold, 5-Fold Country GroupKFold) — all 7 models, unified params!
    print("[CV] Running 5-Fold, 10-Fold, and 5-Fold Country GroupKFold CV for all 7 models...")
    cv_fold_rows = []
    cv_agg_rows = []
    fold_r2_store = {scheme: {oi: {m: [] for m in ALL_MODELS} for oi in (0, 1)} for scheme in ["10-Fold", "GroupKFold-5"]}

    for scheme_lbl, splitter in [
        ("5-Fold", list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(X_df))),
        ("10-Fold", list(KFold(n_splits=10, shuffle=True, random_state=SEED).split(X_df))),
        ("GroupKFold-5", list(GroupKFold(n_splits=5).split(X_df, Y_log, groups=groups_all))),
    ]:
        for m_name in ALL_MODELS:
            print(f"  -> {scheme_lbl} | {m_name}", flush=True)
            pre_f = make_preprocessor(struct_num, CAT_FEATURES_STRUCT, scale_num=(m_name in NEEDS_SCALE))
            m_folds = {0: [], 1: []}
            for fi, (tr_i, va_i) in enumerate(splitter, 1):
                Xtr = pre_f.fit_transform(X_df.iloc[tr_i])
                Xva = pre_f.transform(X_df.iloc[va_i])
                for oi in (0, 1):
                    mdl = build_base_model(m_name, best_params.get(m_name))
                    mdl.fit(Xtr, Y_log[tr_i, oi])
                    p = inv_y(mdl.predict(Xva), True)
                    met = compute_metrics(Y_raw[va_i, oi], p)
                    m_folds[oi].append(met)
                    cv_fold_rows.append({
                        "Scheme": scheme_lbl, "Model": m_name, "Fold": fi,
                        "Output": TARGET_SHORT[TARGETS[oi]],
                        "R2": round(met["R2"], 5), "MAE": round(met["MAE"], 2),
                        "MSE": round(met["MSE"], 2), "RMSE": round(met["RMSE"], 2),
                        "MAPE (%)": round(met["MAPE"], 2), "sMAPE (%)": round(met["sMAPE"], 2),
                    })
                    if scheme_lbl in fold_r2_store:
                        fold_r2_store[scheme_lbl][oi][m_name].append(met["R2"])

            for oi in (0, 1):
                r2v = [d["R2"] for d in m_folds[oi]]
                cv_agg_rows.append({
                    "Scheme": scheme_lbl, "Model": m_name, "Output": TARGET_SHORT[TARGETS[oi]],
                    "Mean R2": round(float(np.mean(r2v)), 4),
                    "SD R2": round(float(np.std(r2v)), 4),
                    "Min R2": round(float(np.min(r2v)), 4),
                    "Max R2": round(float(np.max(r2v)), 4),
                    "Mean MAE": round(float(np.mean([d["MAE"] for d in m_folds[oi]])), 2),
                    "Mean RMSE": round(float(np.mean([d["RMSE"] for d in m_folds[oi]])), 2),
                    "Mean MAPE (%)": round(float(np.mean([d["MAPE"] for d in m_folds[oi]])), 2),
                })

    cv_fold_df = pd.DataFrame(cv_fold_rows)
    cv_agg_df = pd.DataFrame(cv_agg_rows)
    cv_fold_df.to_csv(TABLE_DIR / "TS07_cv_fold_by_fold_all_models.csv", index=False)
    cv_agg_df.to_csv(TABLE_DIR / "T04_cv_aggregated_summary.csv", index=False)
    print("\n=== CV SUMMARY (ALL 7 MODELS, 5-FOLD, 10-FOLD, GROUPKFOLD-5) ===")
    print(cv_agg_df.to_string(index=False))

    # Step 5: Temporal Out-of-Time Split (Train 1995-2019 -> Test 2020-2025) + Diebold-Mariano Test
    print("[TEMPORAL] Running out-of-time evaluation (Train 1995-2019 -> Test 2020-2025)...")
    tr_t_idx = np.where(years_all <= 2019)[0]
    te_t_idx = np.where(years_all >= 2020)[0]
    temp_rows = []
    temp_errs = {0: {}, 1: {}}
    temp_preds = {}
    for m_name in ALL_MODELS:
        pre_tmp = make_preprocessor(struct_num, CAT_FEATURES_STRUCT, scale_num=(m_name in NEEDS_SCALE))
        Xtr = pre_tmp.fit_transform(X_df.iloc[tr_t_idx])
        Xte = pre_tmp.transform(X_df.iloc[te_t_idx])
        temp_preds[m_name] = {}
        for oi in (0, 1):
            mdl = build_base_model(m_name, best_params.get(m_name))
            mdl.fit(Xtr, Y_log[tr_t_idx, oi])
            p = inv_y(mdl.predict(Xte), True)
            temp_preds[m_name][oi] = p
            temp_errs[oi][m_name] = Y_raw[te_t_idx, oi] - p
            met = compute_metrics(Y_raw[te_t_idx, oi], p)
            ci = bootstrap_ci_r2_rmse(Y_raw[te_t_idx, oi], p, n_boot=500)
            temp_rows.append({
                "Model": m_name, "Output": TARGET_SHORT[TARGETS[oi]],
                "N Train (<=2019)": int(len(tr_t_idx)), "N Test (2020-2025)": int(len(te_t_idx)),
                "R2": round(met["R2"], 4), "R2 CI Low": round(ci["R2_lo"], 4), "R2 CI High": round(ci["R2_hi"], 4),
                "MAE": round(met["MAE"], 2), "RMSE": round(met["RMSE"], 2), "MAPE (%)": round(met["MAPE"], 2),
            })
    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(TABLE_DIR / "T06_temporal_out_of_time_2020_2025.csv", index=False)

    # Step 6: Statistical Significance Tests (Friedman + Wilcoxon + Diebold-Mariano)
    print("[STATS] Running Friedman, Holm-Wilcoxon, and Diebold-Mariano tests...")
    stat_rows = []
    # Determine best model on 10-Fold CV for pairwise comparisons
    for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
        mat_10 = np.column_stack([fold_r2_store["10-Fold"][oi][m] for m in ALL_MODELS])
        f_stat, f_p = friedmanchisquare(*[mat_10[:, j] for j in range(len(ALL_MODELS))])
        mean_ranks = pd.Series(stats.rankdata(-mat_10, axis=1).mean(axis=0), index=ALL_MODELS).sort_values()
        best_m = mean_ranks.index[0]
        stat_rows.append({
            "Test": "Friedman Omnibus (10-Fold R²)", "Output": t_lbl,
            "Comparison": "All 7 Models", "Statistic": round(float(f_stat), 4),
            "p-value": float(f_p), "Significant (α=0.05)": bool(f_p < 0.05),
            "Best Model / Rank 1": f"{best_m} (rank={mean_ranks.iloc[0]:.2f})",
        })
        # Pairwise Wilcoxon vs best model with Holm correction
        pvals_w = []
        pairs_w = []
        for m in ALL_MODELS:
            if m == best_m:
                continue
            try:
                w_st, w_p = wilcoxon(fold_r2_store["10-Fold"][oi][best_m], fold_r2_store["10-Fold"][oi][m])
            except ValueError:
                w_st, w_p = 0.0, 1.0
            pvals_w.append(float(w_p))
            pairs_w.append((m, float(w_st), float(w_p)))
        # Holm-Bonferroni adjustment
        order_p = np.argsort(pvals_w)
        adj_p = np.empty(len(pvals_w))
        for k_i, idx_p in enumerate(order_p):
            adj_p[idx_p] = min(1.0, pvals_w[idx_p] * (len(pvals_w) - k_i))
        for (m, w_st, w_p), ap in zip(pairs_w, adj_p):
            stat_rows.append({
                "Test": "Wilcoxon Signed-Rank (Holm)", "Output": t_lbl,
                "Comparison": f"{best_m} vs. {m}", "Statistic": round(w_st, 3),
                "p-value": round(float(ap), 6), "Significant (α=0.05)": bool(ap < 0.05),
                "Best Model / Rank 1": best_m,
            })
        # Diebold-Mariano on Temporal Out-of-Time (2020-2025) vs Ridge & between top ensembles
        for m_b in ["Ridge", "XGBoost", "LightGBM", "CatBoost"]:
            if m_b == best_m:
                continue
            dm_s, dm_p = diebold_mariano_test(temp_errs[oi][best_m], temp_errs[oi][m_b], h=1, power=2)
            stat_rows.append({
                "Test": "Diebold-Mariano (2020-2025)", "Output": t_lbl,
                "Comparison": f"{best_m} vs. {m_b}", "Statistic": round(dm_s, 3),
                "p-value": round(dm_p, 6), "Significant (α=0.05)": bool(dm_p < 0.05),
                "Best Model / Rank 1": best_m if dm_s < 0 else m_b,
            })
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(TABLE_DIR / "T07_statistical_significance_tests.csv", index=False)

    # Step 7: Split Conformal Prediction (90% & 95% Uncertainty Quantification!)
    print("[CONFORMAL] Computing distribution-free 90% and 95% Split Conformal intervals...")
    # Split primary train into proper-train (75%) and calibration (25%), evaluate on primary test!
    idx_ptr, idx_cal = train_test_split(
        idx_tr, test_size=0.25, random_state=SEED, stratify=df_ml.loc[idx_tr, "Income Group"].values
    )
    pre_cp = make_preprocessor(struct_num, CAT_FEATURES_STRUCT, scale_num=False)
    X_ptr = pre_cp.fit_transform(X_df.iloc[idx_ptr])
    X_cal = pre_cp.transform(X_df.iloc[idx_cal])
    X_te_cp = pre_cp.transform(X_df.iloc[idx_te])

    cp_rows = []
    cp_plot_data = {}
    for m_name in ["XGBoost", "LightGBM", "Extra Trees", "CatBoost"]:
        for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
            mdl = build_base_model(m_name, best_params.get(m_name))
            mdl.fit(X_ptr, Y_log[idx_ptr, oi])
            p_cal_log = mdl.predict(X_cal)
            p_te_log = mdl.predict(X_te_cp)
            # Nonconformity score in log space (adaptive multiplicative width on original scale!)
            scores = np.abs(Y_log[idx_cal, oi] - p_cal_log)
            n_cal = len(scores)
            y_te_orig = Y_raw[idx_te, oi]
            for alpha in [0.10, 0.05]:
                q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
                q_hat = float(np.quantile(scores, q_level))
                lo = inv_y(p_te_log - q_hat, True)
                hi = inv_y(p_te_log + q_hat, True)
                picp = float(np.mean((y_te_orig >= lo) & (y_te_orig <= hi)) * 100.0)
                mpiw = float(np.mean(hi - lo))
                wkl = winkler_score(y_te_orig, lo, hi, alpha=alpha)
                cp_rows.append({
                    "Model": m_name, "Output": t_lbl,
                    "Nominal Coverage (%)": int((1 - alpha) * 100),
                    "Empirical PICP (%)": round(picp, 2),
                    "MPIW": round(mpiw, 2),
                    "Winkler Score": round(wkl, 2),
                    "q_hat (log1p)": round(q_hat, 4),
                })
                if m_name == "Extra Trees" and alpha == 0.10:
                    cp_plot_data[oi] = {
                        "y_true": y_te_orig,
                        "y_pred": inv_y(p_te_log, True),
                        "lo": lo, "hi": hi,
                        "income": df_ml.iloc[idx_te]["Income Group"].values,
                        "region": df_ml.iloc[idx_te]["Region Short"].values,
                        "picp": picp, "mpiw": mpiw,
                    }
    cp_df = pd.DataFrame(cp_rows)
    cp_df.to_csv(TABLE_DIR / "T08_conformal_prediction_intervals.csv", index=False)

    # Regional Conformal Coverage check for Extra Trees 90%
    cp_reg_rows = []
    for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
        d = cp_plot_data[oi]
        for inc in INC_ORD:
            mask_i = d["income"] == inc
            if mask_i.sum() >= 5:
                cov = float(np.mean((d["y_true"][mask_i] >= d["lo"][mask_i]) & (d["y_true"][mask_i] <= d["hi"][mask_i])) * 100.0)
                mw = float(np.mean(d["hi"][mask_i] - d["lo"][mask_i]))
                cp_reg_rows.append({"Output": t_lbl, "Income Group": inc, "N": int(mask_i.sum()),
                                    "90% Conformal PICP (%)": round(cov, 2), "Mean Width": round(mw, 2)})
    pd.DataFrame(cp_reg_rows).to_csv(TABLE_DIR / "TS08_conformal_coverage_by_income.csv", index=False)

    # Step 8: Residual Diagnostics for Best Ensemble (Extra Trees & XGBoost)
    print("[RESIDUALS] Running econometric residual diagnostics...")
    best_model_name = holdout_df[(holdout_df["Split"] == "Test") & (holdout_df["Output"] == TARGET_SHORT[TARGETS[0]])].sort_values("R2", ascending=False).iloc[0]["Model"]
    res_diag_rows = []
    for m_name in ["XGBoost", "Extra Trees"]:
        for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
            yt = Y_raw[idx_te, oi]
            yp = holdout_preds[m_name]["pred_te"][:, oi]
            res = yt - yp
            jb_stat, jb_p, skew_r, kurt_r = jarque_bera(res)
            exog_bp = np.column_stack([np.ones(len(yp)), yp])
            bp_stat, bp_p, _, _ = het_breuschpagan(res, exog_bp)
            dw = float(durbin_watson(res[np.argsort(years_all[idx_te])]))
            res_diag_rows.append({
                "Model": m_name, "Output": t_lbl,
                "Mean Residual": round(float(np.mean(res)), 3),
                "Median Residual": round(float(np.median(res)), 3),
                "Residual SD": round(float(np.std(res)), 2),
                "Skewness": round(float(skew_r), 3),
                "Kurtosis": round(float(kurt_r), 3),
                "Jarque-Bera": round(float(jb_stat), 1),
                "JB p-value": float(jb_p),
                "Breusch-Pagan LM": round(float(bp_stat), 2),
                "BP p-value": float(bp_p),
                "Durbin-Watson": round(dw, 3),
            })
    res_diag_df = pd.DataFrame(res_diag_rows)
    res_diag_df.to_csv(TABLE_DIR / "TS09_residual_diagnostics.csv", index=False)

    # Step 9: Lagged Panel (screened raw) & Imputation + Post-2004 Sensitivity
    raw_scr = raw[
        (raw["Domestic Credit By Banks Percent GDP"].isna() | (raw["Domestic Credit By Banks Percent GDP"] <= 350.0))
        & (raw["Broad Money Percent GDP"].isna() | (raw["Broad Money Percent GDP"] <= 500.0))
    ].copy()
    raw_scr.loc[raw_scr["Bank Capital To Assets Percent"] > 100.0, "Bank Capital To Assets Percent"] = np.nan
    lag_df = run_lagged_panel_experiment(raw_scr, struct_num, best_params)
    imp_df = run_imputation_sensitivity(df_ml, struct_num, best_params)
    # Add post-2004 FSI-era sensitivity check to TS06
    df_post04 = df_ml[df_ml["Year"] >= 2005].copy().reset_index(drop=True)
    Xp = df_post04[struct_num + CAT_FEATURES_STRUCT]
    Yp = df_post04[TARGETS].values
    Yp_l = np.column_stack([fwd_y(Yp[:, 0], True), fwd_y(Yp[:, 1], True)])
    trp, vap = train_test_split(np.arange(len(df_post04)), test_size=0.20, random_state=SEED)
    pre_p = make_preprocessor(struct_num, CAT_FEATURES_STRUCT, scale_num=False)
    Xtrp, Xvap = pre_p.fit_transform(Xp.iloc[trp]), pre_p.transform(Xp.iloc[vap])
    post_rows = []
    for m_n in ["XGBoost", "Extra Trees"]:
        rr = {"Imputation Strategy": "FSI/FAS Era Only (2005-2025)", "Model": m_n, "N Rows": int(len(df_post04)), "N Features": int(len(struct_num))}
        for oi, tl in [(0, "T1"), (1, "T2")]:
            md = build_base_model(m_n, best_params.get(m_n))
            md.fit(Xtrp, Yp_l[trp, oi])
            pp = inv_y(md.predict(Xvap), True)
            mt = compute_metrics(Yp[vap, oi], pp)
            rr[f"{tl} R2"] = round(mt["R2"], 4); rr[f"{tl} RMSE"] = round(mt["RMSE"], 2); rr[f"{tl} MAE"] = round(mt["MAE"], 2)
        post_rows.append(rr)
    imp_df = pd.concat([imp_df, pd.DataFrame(post_rows)], ignore_index=True)
    imp_df.to_csv(TABLE_DIR / "TS06_imputation_sensitivity.csv", index=False)

    # Step 10: Permutation Importance Comparison (Extra Trees & XGBoost)
    print("[PERMUTATION] Computing permutation importance...")
    perm_rows = []
    for m_name in ["XGBoost", "Extra Trees"]:
        for oi, t_lbl in [(0, TARGET_SHORT[TARGETS[0]]), (1, TARGET_SHORT[TARGETS[1]])]:
            mdl = fitted_models[m_name][oi]
            pi = permutation_importance(mdl, X_te_t, Y_log[idx_te, oi], n_repeats=10, random_state=SEED, n_jobs=-1, scoring="r2")
            order_p = np.argsort(pi.importances_mean)[::-1]
            for rank_i, f_i in enumerate(order_p[:15], 1):
                perm_rows.append({
                    "Model": m_name, "Output": t_lbl, "Rank": rank_i,
                    "Feature": feat_names_out[f_i],
                    "Mean R2 Drop": round(float(pi.importances_mean[f_i]), 5),
                    "SD R2 Drop": round(float(pi.importances_std[f_i]), 5),
                })
    pd.DataFrame(perm_rows).to_csv(TABLE_DIR / "TS10_permutation_importance.csv", index=False)

    # =========================================================================
    # MAIN MANUSCRIPT FIGURES: Fig05 (Benchmark + Ablation), Fig07 (CV + Temporal + Conformal), Fig08 (Residuals + Shock)
    # =========================================================================

    # Fig05: Leakage Ablation + 7-Model Benchmark
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 7.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    ab_et = ab_df[ab_df["Model"] == "XGBoost"].copy()
    short_ab = [
        "A1: Raw\nUnaudited", "A2: Drop\nCred Proxy", "A3: Drop\nGDP Proxy",
        "A4: No Prox\n+CountryID", "A5: Unscr.\n5-Fold", "A6: Screen\nRaw Y",
        "A7: Screen\nlog1p Y", "A8: GroupKF\n(Country)", "A9: Temp.\n2020-25"
    ]
    x_a = np.arange(len(short_ab)); w_a = 0.36
    b1 = axes[0].bar(x_a - w_a / 2, ab_et["T1 Mean R2"], width=w_a, color="#1B4F72", edgecolor="#222222", label="Bank Credit (% GDP)")
    b2 = axes[0].bar(x_a + w_a / 2, ab_et["T2 Mean R2"], width=w_a, color="#C0392B", edgecolor="#222222", label="GDP Per Capita (USD)")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold", rotation=90)
    axes[0].set_ylim(0, 1.18)
    axes[0].set_xticks(x_a); axes[0].set_xticklabels(short_ab, fontsize=9.2)
    axes[0].set_ylabel("Out-of-Sample R² (XGBoost)", fontweight="bold")
    axes[0].set_title("(a) Proxy-Leakage & Panel-Split Ablation Study", fontweight="bold")
    axes[0].legend(loc="lower left", frameon=True, facecolor="white", fontsize=10.5)
    bold_ticks(axes[0], x_rot=22, x_ha="right")

    # Right: 7-Model Hold-Out R² Comparison (Bank Credit vs GDP/Capita)
    hd_t = holdout_df[holdout_df["Split"] == "Test"].copy()
    t1_vals = hd_t[hd_t["Output"] == TARGET_SHORT[TARGETS[0]]].set_index("Model").reindex(ALL_MODELS)["R2"].values
    t2_vals = hd_t[hd_t["Output"] == TARGET_SHORT[TARGETS[1]]].set_index("Model").reindex(ALL_MODELS)["R2"].values
    t1_vals_plot = np.clip(t1_vals, 0, None)
    t2_vals_plot = np.clip(t2_vals, 0, None)
    y_m = np.arange(len(ALL_MODELS)); h_b = 0.36
    bh1 = axes[1].barh(y_m + h_b / 2, t1_vals_plot, height=h_b, color="#117A65", edgecolor="#222222", label="Bank Credit (% GDP)")
    bh2 = axes[1].barh(y_m - h_b / 2, t2_vals_plot, height=h_b, color="#D68910", edgecolor="#222222", label="GDP Per Capita (USD)")
    for b, raw_v in zip(bh1, t1_vals):
        wv = max(0.0, raw_v)
        lbl_v = f"{raw_v:.3f}" if raw_v >= 0 else f"{raw_v:.3f} (clipped)"
        axes[1].text(wv + 0.015, b.get_y() + b.get_height() / 2, lbl_v, va="center", ha="left", fontsize=9.5,
                     fontweight="bold", color="#C0392B" if raw_v < 0 else "#111111")
    for b, raw_v in zip(bh2, t2_vals):
        wv = max(0.0, raw_v)
        lbl_v = f"{raw_v:.3f}" if raw_v >= 0 else f"{raw_v:.3f} (clipped)"
        axes[1].text(wv + 0.015, b.get_y() + b.get_height() / 2, lbl_v, va="center", ha="left", fontsize=9.5,
                     fontweight="bold", color="#C0392B" if raw_v < 0 else "#111111")
    axes[1].set_xlim(0, 1.15)
    axes[1].set_yticks(y_m); axes[1].set_yticklabels(ALL_MODELS)
    axes[1].set_xlabel("Leak-Free Test R² (80/20 Hold-Out)", fontweight="bold")
    axes[1].set_title("(b) Multi-Model Benchmark (7 Algorithms)", fontweight="bold")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=10.5)
    bold_ticks(axes[1])

    fig.suptitle("Diagnostic Ablation of Data Leakage and Seven-Model Structural Benchmarking",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig05_ablation_and_7model_benchmark.png", tight_rect=[0, 0, 1, 0.955])

    # Fig07: CV Comparison (5-Fold, 10-Fold, GroupKFold-5, Temporal) + Split Conformal Bands
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4))

    for oi, (ax, t_lbl) in enumerate(zip(axes[0], [TARGET_SHORT[TARGETS[0]], TARGET_SHORT[TARGETS[1]]])):
        x_m = np.arange(len(TOP_MODELS)); w_c = 0.20
        s_cols = [("5-Fold", "#1B4F72"), ("10-Fold", "#2874A6"), ("GroupKFold-5", "#117A65"), ("Temporal 20-25", "#C0392B")]
        for si, (slbl, scol) in enumerate(s_cols):
            if slbl.startswith("Temporal"):
                vals = [temp_df[(temp_df["Model"] == m) & (temp_df["Output"] == t_lbl)]["R2"].iloc[0] for m in TOP_MODELS]
            else:
                vals = [cv_agg_df[(cv_agg_df["Scheme"] == slbl) & (cv_agg_df["Model"] == m) & (cv_agg_df["Output"] == t_lbl)]["Mean R2"].iloc[0] for m in TOP_MODELS]
            bs = ax.bar(x_m + (si - 1.5) * w_c, vals, width=w_c, color=scol, edgecolor="#222222", lw=0.6, label=slbl)
            for b in bs:
                hv = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, max(hv, 0.02) + 0.015, f"{hv:.2f}",
                        ha="center", va="bottom", fontsize=8.4, fontweight="bold", rotation=90)
        ax.set_xticks(x_m); ax.set_xticklabels(TOP_MODELS)
        ax.set_ylim(0, 1.18)
        ax.set_ylabel("Mean R² Score", fontweight="bold")
        ax.set_title(f"({'ab'[oi]}) Validation Generalization — {t_lbl}", fontweight="bold")
        ax.legend(loc="lower center", ncol=2, fontsize=9.8, frameon=True, facecolor="white")
        bold_ticks(ax)

    # Bottom Row: Split Conformal 90% Prediction Intervals (sorted subsample for crisp visibility)
    for oi, (ax, t_lbl) in enumerate(zip(axes[1], [TARGET_SHORT[TARGETS[0]], TARGET_SHORT[TARGETS[1]]])):
        d = cp_plot_data[oi]
        order = np.argsort(d["y_pred"])
        step = max(1, len(order) // 85)
        sel = order[::step]
        xs = np.arange(len(sel))
        ax.fill_between(xs, d["lo"][sel], d["hi"][sel], color="#85C1E9", alpha=0.48,
                        label=f"90% Conformal Band (PICP={d['picp']:.1f}%)")
        ax.plot(xs, d["y_pred"][sel], color="#1B4F72", lw=2.2, label="Extra Trees Prediction")
        covered = (d["y_true"][sel] >= d["lo"][sel]) & (d["y_true"][sel] <= d["hi"][sel])
        ax.scatter(xs[covered], d["y_true"][sel][covered], color="#117A65", s=24, zorder=4, label="Covered Actual")
        ax.scatter(xs[~covered], d["y_true"][sel][~covered], color="#C0392B", marker="x", s=42, lw=1.8, zorder=5, label="Outside Band")
        ax.set_xlabel("Test Observations (Sorted by Predicted Value)", fontweight="bold")
        ax.set_ylabel(t_lbl, fontweight="bold")
        ax.set_title(f"({'cd'[oi]}) 90% Split Conformal Intervals — {t_lbl}", fontweight="bold")
        ax.legend(loc="upper left", fontsize=9.8, frameon=True, facecolor="white")
        bold_ticks(ax)

    fig.suptitle("Cross-Validation, Out-of-Time Generalization, and Distribution-Free Conformal Uncertainty",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig07_cv_temporal_and_conformal.png", tight_rect=[0, 0, 1, 0.96])

    # Fig08: Residual Diagnostics & Macro Shock Error Tracking (2008-2009 GFC & 2020 COVID-19)
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.8))
    best_t1 = best_model_name
    for oi, (t_lbl, col_r) in enumerate([(TARGET_SHORT[TARGETS[0]], "#1B4F72"), (TARGET_SHORT[TARGETS[1]], "#C0392B")]):
        yt = Y_raw[idx_te, oi]
        yp = holdout_preds[best_t1]["pred_te"][:, oi]
        res = yt - yp
        # Top: Residual vs Predicted + 0 line
        ax = axes[0, oi]
        ax.scatter(yp, res, alpha=0.45, color=col_r, s=20, edgecolors="none")
        ax.axhline(0, color="#111111", ls="--", lw=2.2)
        ax.set_xlabel(f"Predicted {t_lbl}", fontweight="bold")
        ax.set_ylabel(f"Residual (Actual - Predicted)", fontweight="bold")
        ax.set_title(f"({'ab'[oi]}) Residuals vs. Fitted ({best_t1}, {t_lbl})", fontweight="bold")
        bold_ticks(ax)

        # Bottom: Annual MAE across test years with GFC & COVID shading
        ax2 = axes[1, oi]
        res_yr_df = pd.DataFrame({"Year": years_all[idx_te], "AbsErr": np.abs(res)}).groupby("Year")["AbsErr"].agg(["mean", "median"])
        ax2.axvspan(2007.6, 2009.4, color="#E6B0AA", alpha=0.35, label="2008-2009 GFC")
        ax2.axvspan(2019.6, 2020.6, color="#AED6F1", alpha=0.40, label="2020 COVID-19")
        ax2.plot(res_yr_df.index, res_yr_df["mean"], "o-", color=col_r, lw=2.4, ms=5.5, label="Mean |Error|")
        ax2.plot(res_yr_df.index, res_yr_df["median"], "s--", color="#117A65", lw=2.0, ms=4.5, label="Median |Error|")
        ax2.set_xlabel("Year", fontweight="bold")
        ax2.set_ylabel(f"Absolute Error ({'pp GDP' if oi == 0 else 'USD'})", fontweight="bold")
        ax2.set_title(f"({'cd'[oi]}) Test Error Stability Across Macro Shocks — {t_lbl}", fontweight="bold")
        ax2.legend(loc="upper left", fontsize=9.8, frameon=True, facecolor="white")
        bold_ticks(ax2)

    fig.suptitle(f"Econometric Residual Diagnostics and Macro-Crisis Error Stability ({best_t1})",
                 fontsize=17, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_MAIN_DIR / "Fig08_residual_and_shock_diagnostics.png", tight_rect=[0, 0, 1, 0.96])

    # Supplementary Learning Curves (4 Top Models × 2 Targets, Unified Tuned Params)
    print("[LEARNING CURVES] Generating unified learning curves for top 4 models...")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    ts_frac = np.linspace(0.20, 1.0, 6)
    kf5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for ax, m_name in zip(axes.flat, TOP_MODELS):
        est = build_base_model(m_name, best_params.get(m_name))
        # Evaluate on Target 1 (log1p scale) for clean variance/bias curve
        X_lc = pre_tree.fit_transform(X_df)
        y_lc = Y_log[:, 0]
        tr_sizes, tr_sc, va_sc = [], [], []
        n_tot = len(X_df)
        for frac in ts_frac:
            fold_tr, fold_va = [], []
            for tr_i, va_i in kf5.split(X_df):
                n_use = max(80, int(len(tr_i) * frac))
                sub_tr = tr_i[:n_use]
                mdl = build_base_model(m_name, best_params.get(m_name))
                mdl.fit(X_lc[sub_tr], y_lc[sub_tr])
                fold_tr.append(r2_score(Y_raw[sub_tr, 0], inv_y(mdl.predict(X_lc[sub_tr]), True)))
                fold_va.append(r2_score(Y_raw[va_i, 0], inv_y(mdl.predict(X_lc[va_i]), True)))
            tr_sizes.append(int(0.8 * n_tot * frac))
            tr_sc.append(fold_tr); va_sc.append(fold_va)
        tr_sc = np.array(tr_sc); va_sc = np.array(va_sc)
        tr_m, tr_s = tr_sc.mean(1), tr_sc.std(1)
        va_m, va_s = va_sc.mean(1), va_sc.std(1)
        ax.plot(tr_sizes, tr_m, "o-", color="#1B4F72", lw=2.6, ms=7, label=f"Train R² (Final={tr_m[-1]:.4f})")
        ax.fill_between(tr_sizes, tr_m - tr_s, tr_m + tr_s, color="#1B4F72", alpha=0.16)
        ax.plot(tr_sizes, va_m, "s-", color="#C0392B", lw=2.6, ms=7, label=f"5-Fold CV R² (Final={va_m[-1]:.4f})")
        ax.fill_between(tr_sizes, va_m - va_s, va_m + va_s, color="#C0392B", alpha=0.16)
        ax.set_xlabel("Training Sample Size (Rows)", fontweight="bold")
        ax.set_ylabel("R² (Original Scale, % GDP)", fontweight="bold")
        ax.set_ylim(max(0.3, va_m.min() - 0.08), 1.04)
        ax.set_title(f"{m_name} Learning Curve (Bank Credit)", fontweight="bold")
        ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=10.2)
        bold_ticks(ax)
    fig.suptitle("Unified-Hyperparameter 5-Fold Learning Curves (Leak-Free Structural Features)",
                 fontsize=16.8, fontweight="bold", y=0.995)
    save_pub_fig(fig, FIG_EDA_DIR / "FigS15_learning_curves_top4.png", tight_rect=[0, 0, 1, 0.96])

    # Export Excel Workbook of All Tables
    master_results = {
        "best_params": best_params,
        "best_model_t1": best_model_name,
        "n_raw_complete": int(n_raw_complete),
        "n_screened_removed": int(n_screened_removed),
        "n_cap_masked": int(n_cap_masked),
        "n_primary_total": int(len(df_ml)),
        "n_train": int(len(idx_tr)),
        "n_test": int(len(idx_te)),
        "n_features_raw": int(len(struct_num) + len(CAT_FEATURES_STRUCT)),
        "n_features_encoded": int(len(feat_names_out)),
        "structural_features": struct_num + CAT_FEATURES_STRUCT,
        "holdout_test_top": holdout_df[holdout_df["Split"] == "Test"].to_dict(orient="records"),
        "temporal_2020_2025": temp_df.to_dict(orient="records"),
        "cv_agg": cv_agg_df.to_dict(orient="records"),
        "conformal": cp_df.to_dict(orient="records"),
        "ablation": ab_df.to_dict(orient="records"),
        "lagged": lag_df.to_dict(orient="records"),
        "stat_tests_sample": stat_df.head(6).to_dict(orient="records"),
    }
    with open(METRICS_DIR / "ml_results_summary.json", "w", encoding="utf-8") as f:
        json.dump(master_results, f, indent=2)

    print("[ML PIPELINE] Completed successfully! Best T1 model:", best_model_name)
    return {
        "df_ml": df_ml,
        "struct_num": struct_num,
        "pre_tree": pre_tree,
        "feat_names_out": feat_names_out,
        "fitted_models": fitted_models,
        "idx_tr": idx_tr,
        "idx_te": idx_te,
        "X_tr_t": X_tr_t,
        "X_te_t": X_te_t,
        "Y_raw": Y_raw,
        "Y_log": Y_log,
        "best_params": best_params,
        "master_results": master_results,
    }


if __name__ == "__main__":
    run_ml_pipeline()

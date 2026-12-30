"""Central configuration for paths, features, leakage audits, palettes, and typography."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DATA_CSV = DATA_DIR / "Global-Banking-Finance-ML-Dataset.csv"
DATA_DICT_CSV = DATA_DIR / "data_dictionary_and_sources.csv"

RESULTS_DIR = ROOT_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_MAIN_DIR = FIG_DIR / "main"
FIG_EDA_DIR = FIG_DIR / "eda"
FIG_SHAP_DIR = FIG_DIR / "shap"
FIG_SIM_DIR = FIG_DIR / "simulations"
FIG_DIAG_DIR = FIG_DIR / "diagrams"
TABLE_DIR = RESULTS_DIR / "tables"
ANIM_DIR = RESULTS_DIR / "animations"
METRICS_DIR = RESULTS_DIR / "metrics"

for _d in [
    DATA_DIR, FIG_MAIN_DIR, FIG_EDA_DIR, FIG_SHAP_DIR,
    FIG_SIM_DIR, FIG_DIAG_DIR, TABLE_DIR, ANIM_DIR, METRICS_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
DPI = 300

TARGETS = [
    "Domestic Credit By Banks Percent GDP",
    "GDP Per Capita Current USD",
]
TARGET_SHORT = {
    "Domestic Credit By Banks Percent GDP": "Bank Credit (% GDP)",
    "GDP Per Capita Current USD": "GDP Per Capita (USD)",
}

# Columns excluded from strictly leak-free structural modeling
LEAK_FEATURES = [
    "Domestic Credit Private Sector Percent GDP",   # Near-identity proxy of Target 1
    "Domestic Credit Financial Sector Percent GDP", # Aggregate superset (78.3% missing)
    "GDP Current USD",                              # Direct numerator of Target 2
    "Income Level",                                 # World Bank threshold bucket of income
    "Country Name",                                 # High-cardinality entity identifier
    "Country Code",                                 # High-cardinality entity identifier
]

# Nominal structural categorical column (one-hot encoded)
CAT_FEATURES_STRUCT = ["Region"]

# Accounting identity redundancy (Lending - Deposit == Spread)
IDENTITY_COLS = ["Interest Rate Spread Percent"]

REGION_MAP = {
    "East Asia & Pacific": "East Asia & Pacific",
    "Europe & Central Asia": "Europe & C. Asia",
    "Latin America & Caribbean": "Latin America",
    "Middle East, North Africa, Afghanistan & Pakistan": "MENA & Pak.",
    "North America": "North America",
    "South Asia": "South Asia",
    "Sub-Saharan Africa": "Sub-Saharan Africa",
}

INCOME_SHORT_MAP = {
    "Low income": "Low Income",
    "Lower middle income": "Lower-Mid",
    "Upper middle income": "Upper-Mid",
    "High income": "High Income",
    "Not classified": "Unclassified",
}

INC_ORD = ["Low Income", "Lower-Mid", "Upper-Mid", "High Income"]
CRED_ORD = ["Low Credit", "Medium Credit", "High Credit"]
DEC_ORD = ["1995-2004", "2005-2014", "2015-2025"]

# Short publication-grade feature labels (no underscores, readable on plots)
FEAT_SHORT = {
    "Year": "Year",
    "Bank Nonperforming Loans Percent": "NPL Ratio (%)",
    "Bank Capital To Assets Percent": "Capital-to-Assets (%)",
    "Bank Liquid Reserves Percent": "Liquid Reserves (%)",
    "Domestic Credit Private Sector Percent GDP": "Private Sector Credit (% GDP)",
    "Domestic Credit By Banks Percent GDP": "Bank Credit (% GDP)",
    "Domestic Credit Financial Sector Percent GDP": "Financial Sector Credit (% GDP)",
    "Lending Interest Rate Percent": "Lending Rate (%)",
    "Deposit Interest Rate Percent": "Deposit Rate (%)",
    "Interest Rate Spread Percent": "Interest Spread (%)",
    "Real Interest Rate Percent": "Real Interest Rate (%)",
    "Broad Money Percent GDP": "Broad Money (% GDP)",
    "Broad Money Growth Percent": "Broad Money Growth (%)",
    "Commercial Bank Branches Per 100k Adults": "Bank Branches (/100k)",
    "ATMs Per 100k Adults": "ATMs (/100k)",
    "Market Cap Listed Companies Percent GDP": "Market Cap (% GDP)",
    "GDP Current USD": "GDP (Current USD)",
    "GDP Growth Annual Percent": "GDP Growth (%)",
    "GDP Per Capita Current USD": "GDP Per Capita (USD)",
    "Inflation Consumer Prices Percent": "CPI Inflation (%)",
    "Unemployment Rate Percent": "Unemployment (%)",
    "Official Exchange Rate LCU Per USD": "Exchange Rate (LCU/USD)",
    "Total Reserves USD": "Total Reserves (USD)",
    "Current Account Balance Percent GDP": "Current Account (% GDP)",
    "FDI Net Inflows Percent GDP": "FDI Inflows (% GDP)",
    "Trade Percent GDP": "Trade Openness (% GDP)",
    "Region": "Region",
}

# Colorblind-safe, high-contrast academic palette
PALETTE = [
    "#1B4F72",  # Deep Navy
    "#C0392B",  # Crimson Red
    "#117A65",  # Deep Teal
    "#D68910",  # Rich Amber
    "#6C3483",  # Royal Purple
    "#2874A6",  # Steel Blue
    "#A04000",  # Burnt Sienna
    "#145A32",  # Forest Green
]

MODEL_COLORS = {
    "Ridge": "#5D6D7E",
    "Random Forest": "#1F618D",
    "Extra Trees": "#117A65",
    "XGBoost": "#C0392B",
    "LightGBM": "#6C3483",
    "CatBoost": "#D68910",
    "MLP": "#2E86C1",
}

MODEL_PANEL_COLORS = {
    "XGBoost": ["#1B4F72", "#C0392B", "#117A65", "#922B21"],
    "LightGBM": ["#6C3483", "#CA6F1E", "#1F618D", "#B03A2E"],
    "Extra Trees": ["#196F3D", "#C2185B", "#283593", "#D35400"],
    "CatBoost": ["#9C640C", "#1B4F72", "#7D3C98", "#A93226"],
}

"""Master execution entry point for the complete Global Banking & Finance Q1 pipeline."""

import os
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg", force=True)

import time
import pandas as pd
from src.config import TABLE_DIR
from src.data_audit import run_data_audit
from src.eda_plots import generate_all_eda
from src.ml_pipeline import run_ml_pipeline
from src.shap_analysis import run_shap_analysis
from src.simulations import run_simulations
from src.architecture_diagrams import generate_graphical_abstract_and_diagrams


def export_excel_workbook():
    """Bundle all generated CSV tables into a single auditable Excel workbook."""
    out_xlsx = TABLE_DIR / "All_Tables_Global_Banking_Finance_Q1.xlsx"
    csv_files = sorted(TABLE_DIR.glob("*.csv"))
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for fp in csv_files:
            sheet_name = fp.stem[:31]
            df_t = pd.read_csv(fp)
            df_t.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"[EXCEL] Exported {len(csv_files)} tables to {out_xlsx.name}")


def main():
    t0 = time.time()
    print("=" * 80)
    print("GLOBAL BANKING & FINANCE Q1 PIPELINE — FULL REPRODUCIBLE EXECUTION")
    print("=" * 80)
    run_data_audit()
    generate_all_eda()
    ctx = run_ml_pipeline()
    run_shap_analysis(ctx)
    run_simulations(ctx)
    generate_graphical_abstract_and_diagrams()
    export_excel_workbook()
    print("=" * 80)
    print(f"PIPELINE COMPLETED SUCCESSFULLY in {time.time() - t0:.1f} seconds.")
    print("=" * 80)


if __name__ == "__main__":
    main()

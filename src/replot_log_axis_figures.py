"""Regenerate the five log-axis forest plots from published CSV tables only."""
from __future__ import annotations

from importlib import import_module
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "docs" / "tables"
sys.path.insert(0, str(ROOT / "src"))

cox = import_module("05_cox")
robustness = import_module("05_cox_robustness")
franchise_types = import_module("05_cox_franchise_types")
extended_period = import_module("07_extended_period")


def main() -> None:
    cox.configure_matplotlib()

    cox.plot_forest(pd.read_csv(TABLE / "05_cox_coefficients.csv", encoding="utf-8-sig"))
    robustness.plot_competition_forest(
        pd.read_csv(TABLE / "05_cox_robustness_radius_coefficients.csv", encoding="utf-8-sig"),
        pd.read_csv(TABLE / "05_cox_robustness_sample_coefficients.csv", encoding="utf-8-sig"),
    )
    franchise_types.plot_distance(
        pd.read_csv(TABLE / "05_cox_franchise_types_coefficients.csv", encoding="utf-8-sig"),
        ROOT / "docs" / "figures" / "05_cox_franchise_types_distance.png",
    )
    extended_period.plot_period(
        pd.read_csv(TABLE / "07_extended_period_coefficients.csv", encoding="utf-8-sig")
    )
    comparison = pd.read_csv(TABLE / "07_extended_main_comparison.csv", encoding="utf-8-sig")
    extended_period.plot_comparison(comparison.iloc[[0]].copy(), comparison.iloc[[1]].copy())
    print("Regenerated five log-axis figures from docs/tables CSV files only.")


if __name__ == "__main__":
    main()

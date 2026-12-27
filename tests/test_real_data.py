"""Regression tests on the real UCI Online Retail II dataset.

The committed file ``data/raw/online_retail_ii.csv.gz`` is the combined
"Year 2009-2010" and "Year 2010-2011" workbook sheets (1,067,371 rows),
rebuilt by ``src/download_data.py`` from the UCI archive.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import rfm_analysis as ra

ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = ROOT / "data" / "raw" / "online_retail_ii.csv.gz"


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return ra.load_data(REAL_PATH)


@pytest.fixture(scope="module")
def cleaned(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    return ra.clean_data(raw, outlier_policy="drop")


@pytest.fixture(scope="module")
def scored(cleaned: tuple[pd.DataFrame, list[str]]) -> pd.DataFrame:
    clean_df, _ = cleaned
    return ra.segment_customers(ra.score_rfm(ra.compute_rfm(clean_df, net_returns=True)))


def test_real_raw_file_shape_and_quality(raw: pd.DataFrame) -> None:
    assert raw.shape == (1_067_371, 8)
    assert raw["InvoiceDate"].min() == pd.Timestamp("2009-12-01 07:45:00")
    assert raw["InvoiceDate"].max() == pd.Timestamp("2011-12-09 12:50:00")
    info = ra.inspect_data(raw)
    assert info["missing"]["CustomerID"] == 243_007
    assert info["missing_description"] == 4_382
    assert info["duplicates"] == 34_335
    assert info["negative_quantity"] == 22_950
    assert info["cancelled_invoice_rows"] == 19_494
    assert info["non_positive_price"] == 6_207


def test_real_cleaning_keeps_returns_and_drops_both_fence_outliers(
    cleaned: tuple[pd.DataFrame, list[str]],
) -> None:
    df, log = cleaned
    ra.validate_clean_data(df)
    assert len(df) == 797_790
    assert df["CustomerID"].nunique() == 5_939
    assert df["Product"].nunique() == 5_255
    assert (df["Quantity"] > 0).sum() == 779_400
    assert (df["Quantity"] < 0).sum() == 18_390
    # Cancelled "C" invoices and negative-quantity lines are both returns.
    returns = df["Quantity"] < 0
    assert df.loc[returns, "InvoiceNo"].str.upper().str.startswith("C").all()
    assert df.loc[~returns, "Quantity"].gt(0).all()
    assert df.loc[df["Quantity"] > 0, "TotalPrice"].sum() == pytest.approx(17_296_366.36, abs=0.01)
    assert df.loc[returns, "TotalPrice"].sum() == pytest.approx(-1_084_812.98, abs=0.01)
    assert df["TotalPrice"].sum() == pytest.approx(16_211_553.38, abs=0.01)
    assert any("netted" in entry for entry in log)

    keep, _ = ra.clean_data(ra.load_data(REAL_PATH), outlier_policy="keep")
    audit = ra.outlier_audit(keep)
    assert audit["n"] == 25
    assert audit["n_both"] == 25
    assert audit["q_upper"] == 42.0
    assert audit["p_upper"] == pytest.approx(11.25, abs=1e-9)
    assert audit["qty_min"] == 48 and audit["qty_max"] == 200
    assert audit["price_min"] == pytest.approx(12.48, abs=0.01)
    assert audit["price_max"] == pytest.approx(649.5, abs=0.01)
    assert audit["revenue"] == pytest.approx(78_437.91, abs=0.01)
    assert audit["share_pct"] == pytest.approx(0.4514, abs=0.01)
    assert len(keep) == len(df) + 25


def test_real_headline_segments(scored: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    df, _ = cleaned
    rfm_all = ra.compute_rfm(df, net_returns=True)
    assert len(rfm_all) == 5_878
    excluded = rfm_all.loc[rfm_all["Monetary"] <= 0]
    assert len(excluded) == 42
    assert excluded["Monetary"].sum() == pytest.approx(-72_403.74, abs=0.01)
    assert rfm_all["Monetary"].sum() == pytest.approx(16_272_603.05, abs=0.01)

    assert len(scored) == 5_836
    assert scored["Monetary"].sum() == pytest.approx(16_345_006.79, abs=0.01)
    summary = ra.segment_summary(scored)
    counts = summary.set_index("Segment")["CustomerCount"].to_dict()
    assert counts == {
        "Champions": 1_255,
        "Loyal Customers": 1_133,
        "Hibernating": 1_348,
        "Need Attention": 633,
        "At Risk": 461,
        "Can't Lose Them": 390,
        "New Customers": 353,
        "Promising": 263,
    }
    top2 = summary.loc[summary["Segment"].isin(["Champions", "Loyal Customers"])]
    assert top2["CustomerCount"].sum() == 2_388
    assert top2["NetRevenue"].sum() == pytest.approx(13_787_122.25, abs=0.01)
    assert top2["RevenueSharePct"].sum() == pytest.approx(84.35, abs=0.01)
    pool = summary.loc[summary["Segment"].isin(["Can't Lose Them", "At Risk"])]
    assert pool["CustomerCount"].sum() == 851
    assert pool["NetRevenue"].sum() == pytest.approx(1_598_557.54, abs=0.01)
    assert pool["RevenueSharePct"].sum() == pytest.approx(9.78, abs=0.01)


def test_real_statistical_tests_and_categories(scored: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    tests = ra.statistical_tests(scored).set_index("Metric")
    assert tests.loc["Monetary", "p_value"] < 1e-100
    assert tests.loc["Monetary", "cliffs_delta"] == pytest.approx(0.673, abs=0.002)
    assert tests.loc["ReturnRate", "cliffs_delta"] == pytest.approx(0.412, abs=0.002)
    # Real return rates do not support the synthetic-data story; the test is
    # significant in the opposite direction at customer level.
    assert tests.loc["ReturnRate", "p_value"] < 1e-100

    df, _ = cleaned
    categories = df.assign(Category=ra.assign_category(df["Product"])).groupby("Category")["TotalPrice"].sum()
    assert categories.sum() == pytest.approx(df["TotalPrice"].sum(), abs=0.01)
    assert categories.idxmax() == "Bags & Storage"
    assert ra.assign_category(pd.Series(["JUMBO BAG RED RETROSPOT"])).iloc[0] == "Bags & Storage"
    assert ra.assign_category(pd.Series(["95217", "BANK CHARGES", "POSTAGE"])).tolist() == [
        "Other / Uncategorised"] * 3


def test_real_sensitivity_runs_all_scenarios(raw: pd.DataFrame) -> None:
    sens = ra.sensitivity_analysis(raw).set_index("Scenario")
    assert len(sens) == 6
    primary = sens.iloc[0]
    assert primary["CustomersScored"] == 5_836
    assert primary["NetRevenue"] == pytest.approx(16_345_006.79, abs=0.01)
    assert primary["Top2RevenueSharePct"] == pytest.approx(84.35, abs=0.02)
    assert sens.loc[sens.index.str.startswith("Ignore returns"), "CustomersScored"].iloc[0] == 5_878
    assert sens.loc[sens.index.str.startswith("Winsorize"), "CustomersScored"].iloc[0] == 5_825
    assert primary["NetRevenue"] > sens.loc[sens.index.str.startswith("Winsorize"), "NetRevenue"].iloc[0]

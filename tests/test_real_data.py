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


def test_real_non_product_audit_before_outlier_audit(raw: pd.DataFrame) -> None:
    audit = ra.non_product_audit(raw)
    assert audit["Rows"].sum() == 3_746
    assert audit["NetValue"].sum() == pytest.approx(-67_363.00, abs=0.01)
    assert audit["GrossValue"].sum() == pytest.approx(307_526.55, abs=0.01)
    assert audit["ReturnsValue"].sum() == pytest.approx(-374_889.55, abs=0.01)
    assert set(audit["StockCode"]) == {
        "POST", "M", "C2", "D", "23444", "ADJUST", "BANK CHARGES", "PADS",
        "23574", "CRUK", "DOT", "TEST001", "ADJUST2", "TEST002",
    }
    by_code = audit.set_index("StockCode")
    assert by_code.loc["POST", "Rows"] == 1_983
    assert by_code.loc["POST", "NetValue"] == pytest.approx(110_338.51, abs=0.01)
    assert by_code.loc["DOT", "Rows"] == 16
    assert by_code.loc["DOT", "NetValue"] == pytest.approx(11_906.36, abs=0.01)
    assert by_code.loc["23444", "Rows"] == 80
    assert by_code.loc["23574", "Rows"] == 16
    # SP1002 is a real product (KID'S CHALKBOARD/EASEL) and must be kept.
    assert "SP1002" not in by_code.index


def test_real_cleaning_keeps_returns_and_drops_both_fence_outliers(
    cleaned: tuple[pd.DataFrame, list[str]],
) -> None:
    df, log = cleaned
    ra.validate_clean_data(df)
    assert len(df) == 794_044
    assert df["CustomerID"].nunique() == 5_875
    assert df["Product"].nunique() == 5_240
    assert (df["Quantity"] > 0).sum() == 776_461
    assert (df["Quantity"] < 0).sum() == 17_583
    # Cancelled "C" invoices and negative-quantity lines are both returns.
    returns = df["Quantity"] < 0
    assert df.loc[returns, "InvoiceNo"].str.upper().str.startswith("C").all()
    assert df.loc[~returns, "Quantity"].gt(0).all()
    assert df.loc[df["Quantity"] > 0, "TotalPrice"].sum() == pytest.approx(16_988_839.81, abs=0.01)
    assert df.loc[returns, "TotalPrice"].sum() == pytest.approx(-709_923.43, abs=0.01)
    assert df["TotalPrice"].sum() == pytest.approx(16_278_916.38, abs=0.01)
    assert "SP1002" in set(df["StockCode"])
    assert any("Excluded 3,746 non-product adjustment rows" in entry for entry in log)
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
    assert audit["share_pct"] == pytest.approx(0.4596, abs=0.001)
    assert len(keep) == len(df) + 25


def test_real_headline_segments(scored: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    df, _ = cleaned
    rfm_all = ra.compute_rfm(df, net_returns=True)
    assert len(rfm_all) == 5_852
    excluded = rfm_all.loc[rfm_all["Monetary"] <= 0]
    assert len(excluded) == 21
    assert excluded["Monetary"].sum() == pytest.approx(-4_045.62, abs=0.01)
    assert rfm_all["Monetary"].sum() == pytest.approx(16_280_322.51, abs=0.01)

    assert len(scored) == 5_831
    assert scored["Monetary"].sum() == pytest.approx(16_284_368.13, abs=0.01)
    summary = ra.segment_summary(scored)
    counts = summary.set_index("Segment")["CustomerCount"].to_dict()
    assert counts == {
        "Champions": 1_247,
        "Loyal Customers": 1_130,
        "Hibernating": 1_341,
        "Need Attention": 632,
        "At Risk": 461,
        "Can't Lose Them": 394,
        "New Customers": 359,
        "Promising": 267,
    }
    top2 = summary.loc[summary["Segment"].isin(["Champions", "Loyal Customers"])]
    assert top2["CustomerCount"].sum() == 2_377
    assert top2["NetRevenue"].sum() == pytest.approx(13_658_779.81, abs=0.01)
    assert top2["RevenueSharePct"].sum() == pytest.approx(83.88, abs=0.02)
    pool = summary.loc[summary["Segment"].isin(["Can't Lose Them", "At Risk"])]
    assert pool["CustomerCount"].sum() == 855
    assert pool["NetRevenue"].sum() == pytest.approx(1_644_713.75, abs=0.01)
    assert pool["RevenueSharePct"].sum() == pytest.approx(10.10, abs=0.02)


def test_real_concentration_and_order_value_breakeven(
    scored: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]],
) -> None:
    df, _ = cleaned
    conc = ra.concentration_metrics(scored)
    assert conc["Top1PctRevenueSharePct"] == pytest.approx(31.09, abs=0.02)
    assert conc["Top5PctRevenueSharePct"] == pytest.approx(50.99, abs=0.02)
    assert conc["Top10PctRevenueSharePct"] == pytest.approx(63.09, abs=0.02)
    assert conc["Top1CustomerRevenueSharePct"] == pytest.approx(3.42, abs=0.02)
    assert conc["Top10CustomersRevenueSharePct"] == pytest.approx(16.15, abs=0.02)
    assert conc["Gini"] == pytest.approx(0.7351, abs=0.001)
    assert conc["HHI"] == pytest.approx(42.74, abs=0.05)
    assert conc["CustomersFor50PctRevenue"] == 275
    assert conc["CustomersFor80PctRevenue"] == 1_381

    trimmed = ra.concentration_sensitivity(scored).set_index("TrimmedTopPct")
    assert trimmed.loc[10.0, "ExcludedCustomers"] == 584
    assert trimmed.loc[10.0, "Top2RevenueSharePct"] == pytest.approx(65.32, abs=0.02)
    assert trimmed.loc[10.0, "PoolRevenueSharePct"] == pytest.approx(19.01, abs=0.02)
    assert trimmed.loc[10.0, "PoolRevenue"] == pytest.approx(1_142_543.22, abs=0.01)

    by_seg = ra.segment_concentration(scored).set_index("Segment")
    assert by_seg.loc["Champions", "Top10PctRevenueSharePct"] == pytest.approx(55.15, abs=0.02)
    assert by_seg.loc["At Risk", "Gini"] == pytest.approx(0.1161, abs=0.001)

    values = ra.segment_order_values(df, scored).set_index("Segment")
    assert values.loc["Can't Lose Them", "AvgNetOrderValue"] == pytest.approx(495.45, abs=0.01)
    assert values.loc["At Risk", "AvgNetOrderValue"] == pytest.approx(290.29, abs=0.01)
    assert values.loc["Champions", "MedianNetOrderValue"] == pytest.approx(310.48, abs=0.01)

    assert ra.breakeven_response_rate(50, values.loc["Can't Lose Them", "AvgNetOrderValue"]) == pytest.approx(0.1009, abs=0.001)
    assert ra.breakeven_response_rate(30, values.loc["At Risk", "AvgNetOrderValue"], margin=0.30) == pytest.approx(0.3445, abs=0.001)
    assert ra.breakeven_margin_at_response(50, values.loc["Can't Lose Them", "AvgNetOrderValue"], 0.15) == pytest.approx(0.6728, abs=0.001)


def test_real_statistical_tests_and_categories(scored: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    tests = ra.statistical_tests(scored).set_index("Metric")
    assert tests.loc["Monetary", "p_value"] < 1e-100
    assert tests.loc["Monetary", "cliffs_delta"] == pytest.approx(0.677, abs=0.002)
    assert tests.loc["ReturnRate", "cliffs_delta"] == pytest.approx(0.406, abs=0.002)
    # Real return rates do not support the synthetic-data story; the test is
    # significant in the opposite direction at customer level.
    assert tests.loc["ReturnRate", "p_value"] < 1e-100

    df, _ = cleaned
    categories = df.assign(Category=ra.assign_category(df["Product"])).groupby("Category")["TotalPrice"].sum()
    assert categories.sum() == pytest.approx(df["TotalPrice"].sum(), abs=0.01)
    assert categories.idxmax() == "Bags & Storage"
    assert ra.assign_category(pd.Series(["JUMBO BAG RED RETROSPOT"])).iloc[0] == "Bags & Storage"
    # The category mapper itself is unchanged; non-product descriptions are removed upstream.
    assert ra.assign_category(pd.Series(["95217", "BANK CHARGES", "POSTAGE"])).tolist() == [
        "Other / Uncategorised"] * 3
    assert not df["StockCode"].isin(["POST", "DOT", "M", "D", "C2", "BANK CHARGES"]).any()


def test_real_sensitivity_runs_all_scenarios(raw: pd.DataFrame) -> None:
    sens = ra.sensitivity_analysis(raw).set_index("Scenario")
    assert len(sens) == 7
    primary = sens.iloc[0]
    assert primary["CustomersScored"] == 5_831
    assert primary["NetRevenue"] == pytest.approx(16_284_368.13, abs=0.01)
    assert primary["Top2RevenueSharePct"] == pytest.approx(83.88, abs=0.02)
    assert primary["AtRiskPoolCustomers"] == 855
    assert primary["AtRiskPoolRevenue"] == pytest.approx(1_644_713.75, abs=0.01)

    include_np = sens.loc[sens.index.str.startswith("Include non-product")].iloc[0]
    assert include_np["CustomersScored"] == 5_836
    assert include_np["NetRevenue"] == pytest.approx(16_345_006.78, abs=0.01)
    assert include_np["Top2RevenueSharePct"] == pytest.approx(84.35, abs=0.02)
    assert include_np["AtRiskPoolCustomers"] == 851
    assert include_np["SameSegmentAsPrimaryPct"] == pytest.approx(98.7, abs=0.1)

    assert sens.loc[sens.index.str.startswith("Ignore returns"), "CustomersScored"].iloc[0] == 5_852
    assert sens.loc[sens.index.str.startswith("Winsorize"), "CustomersScored"].iloc[0] == 5_816
    assert primary["NetRevenue"] > sens.loc[sens.index.str.startswith("Winsorize"), "NetRevenue"].iloc[0]

"""Unit and regression tests for the RFM pipeline on the synthetic test file.

Headline analysis runs on the real UCI Online Retail II dataset; these tests use
the deterministic synthetic file (``data/test_data/``) so expected values are
exact and fast. Real-data checks live in ``tests/test_real_data.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import generate_data
import rfm_analysis as ra

ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_PATH = ROOT / "data" / "test_data" / "online_retail_ii_synthetic.csv"

EXPECTED_SEGMENTS = {
    "Champions", "Loyal Customers", "Can't Lose Them", "At Risk",
    "Promising", "New Customers", "Hibernating", "Need Attention",
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return ra.load_data(TEST_DATA_PATH)


@pytest.fixture(scope="module")
def cleaned(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    return ra.clean_data(raw, outlier_policy="drop")


@pytest.fixture(scope="module")
def scored(cleaned: tuple[pd.DataFrame, list[str]]) -> pd.DataFrame:
    clean_df, _ = cleaned
    return ra.segment_customers(ra.score_rfm(ra.compute_rfm(clean_df, net_returns=True)))


# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------
def test_generator_reproduces_checked_in_raw_file() -> None:
    generated = generate_data.generate(seed=2025)
    generated["InvoiceDate"] = pd.to_datetime(generated["InvoiceDate"])
    checked_in = ra.load_data(TEST_DATA_PATH)
    pd.testing.assert_frame_equal(generated, checked_in)


def test_generator_injects_documented_quality_issues() -> None:
    raw = generate_data.generate(seed=2025)
    assert raw.shape == (5100, 8)
    assert raw["CustomerID"].isna().sum() == 433
    assert raw.duplicated().sum() == 100
    assert (raw["Quantity"] < 0).sum() == 253
    assert (raw["UnitPrice"] <= 0).sum() == 152
    assert raw["Description"].str.contains(r"[a-z]").sum() > 0


# ---------------------------------------------------------------------------
# Cleaning and validation
# ---------------------------------------------------------------------------
def test_inspect_data_raw_summary(raw: pd.DataFrame) -> None:
    info = ra.inspect_data(raw)
    assert info["shape"] == (5100, 8)
    assert info["missing"]["CustomerID"] == 433
    assert info["duplicates"] == 100
    assert info["negative_quantity"] == 253
    assert info["non_positive_price"] == 152
    assert info["date_range"] == ("2023-01-01 00:00:00", "2024-12-31 00:00:00")


def test_outlier_audit_flags_only_the_injected_extreme_rows(raw: pd.DataFrame) -> None:
    base = raw.dropna(subset=["CustomerID"]).drop_duplicates().copy()
    audit = ra.outlier_audit(base)
    assert audit["n"] == 46
    assert audit["n_both"] == 46
    assert audit["n_qty_only"] == 0
    assert audit["n_price_only"] == 0
    assert audit["q_upper"] == 45.0
    assert audit["p_upper"] == pytest.approx(443.61, abs=0.01)
    assert audit["qty_min"] == 127 and audit["qty_max"] == 480
    assert audit["price_min"] == pytest.approx(548.42, abs=0.01)
    assert audit["price_max"] == pytest.approx(1926.33, abs=0.01)
    assert audit["normal_qty_min"] == 1 and audit["normal_qty_max"] == 19
    assert audit["normal_price_min"] == pytest.approx(5.08, abs=0.01)
    assert audit["normal_price_max"] == pytest.approx(199.97, abs=0.01)
    assert audit["revenue"] == pytest.approx(15_880_473.16, abs=0.01)
    assert audit["share_pct"] == pytest.approx(79.10, abs=0.01)


def test_clean_data_contract(cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    df, log = cleaned
    ra.validate_clean_data(df)  # must not raise

    assert len(df) == 4390
    assert df["CustomerID"].nunique() == 500
    assert df["Product"].nunique() == 10
    assert (df["Quantity"] > 0).sum() == 4163
    assert (df["Quantity"] < 0).sum() == 227
    assert df["CustomerID"].notna().all()
    assert not df.duplicated().any()
    assert df["UnitPrice"].gt(0).all()
    assert pd.api.types.is_integer_dtype(df["Quantity"])
    assert np.allclose(df["TotalPrice"], df["Quantity"] * df["UnitPrice"])
    assert df.loc[df["Quantity"] > 0, "TotalPrice"].sum() == pytest.approx(4_195_598.90, abs=0.01)
    assert df.loc[df["Quantity"] < 0, "TotalPrice"].sum() == pytest.approx(-207_036.12, abs=0.01)
    assert df["TotalPrice"].sum() == pytest.approx(3_988_562.78, abs=0.01)

    # Original description casing is preserved (not title-cased).
    assert df["Description"].str.contains(r"[a-z]").sum() > 0
    assert df["Product"].str.isupper().all()
    assert any("no title-casing" in entry for entry in log)
    assert any("netted" in entry for entry in log)


def test_clean_data_outlier_policies(raw: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    primary, _ = cleaned
    kept, _ = ra.clean_data(raw, outlier_policy="keep")
    capped, _ = ra.clean_data(raw, outlier_policy="cap")

    assert len(kept) == len(capped) == len(primary) + 46 == 4436
    assert kept["TotalPrice"].sum() > primary["TotalPrice"].sum() + 15_000_000
    # Capping replaces extreme rows with fence values, inventing revenue versus dropping.
    assert capped["TotalPrice"].sum() > primary["TotalPrice"].sum() + 900_000
    assert kept["Quantity"].max() == 480
    assert capped["Quantity"].max() <= 45  # only the capped fence remains
    assert capped["UnitPrice"].max() == pytest.approx(443.61, abs=1e-9)


def test_clean_data_rejects_unknown_policy(raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="outlier_policy"):
        ra.clean_data(raw, outlier_policy="invalid")  # type: ignore[arg-type]


def test_validate_clean_data_catches_broken_contracts(cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    df, _ = cleaned
    bad = df.copy()
    bad.loc[bad.index[0], "CustomerID"] = np.nan
    with pytest.raises(AssertionError, match="CustomerID"):
        ra.validate_clean_data(bad)

    bad = df.copy()
    bad.loc[bad.index[0], "UnitPrice"] = 0.0
    with pytest.raises(AssertionError, match="UnitPrice"):
        ra.validate_clean_data(bad)

    bad = df.copy()
    bad.loc[bad.index[0], "TotalPrice"] += 1.0
    with pytest.raises(AssertionError, match="TotalPrice"):
        ra.validate_clean_data(bad)


# ---------------------------------------------------------------------------
# RFM computation on a small hand-made table
# ---------------------------------------------------------------------------
def _tiny_transactions() -> pd.DataFrame:
    return pd.DataFrame({
        "InvoiceNo": ["INV1", "INV2", "INV3", "INV4", "INV5", "INV6", "INV7", "INV8"],
        "CustomerID": ["C1", "C1", "C1", "C2", "C2", "C3", "C4", "C4"],
        "InvoiceDate": pd.to_datetime([
            "2024-01-01", "2024-01-15", "2024-01-20", "2024-01-10",
            "2024-01-20", "2024-01-05", "2024-01-02", "2024-01-03",
        ]),
        "Quantity": [2, 1, -1, 3, 2, 1, 1, -2],
        "UnitPrice": [10.0, 10.0, 10.0, 5.0, 5.0, 100.0, 5.0, 5.0],
    }).assign(TotalPrice=lambda d: d["Quantity"] * d["UnitPrice"])


def test_compute_rfm_hand_made_table_nets_returns() -> None:
    rfm = ra.compute_rfm(_tiny_transactions(), net_returns=True).set_index("CustomerID")

    # Reference date is the day after the latest positive sale (2024-01-20 -> 2024-01-21).
    assert rfm.loc["C1", "Recency"] == 6       # last positive invoice Jan 15, return Jan 20 ignored
    assert rfm.loc["C1", "Frequency"] == 2     # INV1 + INV2; return invoice INV3 not counted
    assert rfm.loc["C1", "GrossMonetary"] == pytest.approx(30.0)
    assert rfm.loc["C1", "ReturnsValue"] == pytest.approx(-10.0)
    assert rfm.loc["C1", "Monetary"] == pytest.approx(20.0)

    assert rfm.loc["C2", "Recency"] == 1
    assert rfm.loc["C2", "Frequency"] == 2
    assert rfm.loc["C2", "Monetary"] == pytest.approx(25.0)

    assert rfm.loc["C3", "Recency"] == 16
    assert rfm.loc["C3", "Frequency"] == 1
    assert rfm.loc["C3", "Monetary"] == pytest.approx(100.0)

    # C4 bought $5 and returned $10: net -$5, still present in the raw RFM table.
    assert rfm.loc["C4", "Recency"] == 19
    assert rfm.loc["C4", "Frequency"] == 1
    assert rfm.loc["C4", "ReturnsValue"] == pytest.approx(-10.0)
    assert rfm.loc["C4", "Monetary"] == pytest.approx(-5.0)

    assert rfm["Recency"].dtype.kind == "i"
    assert rfm["Frequency"].dtype.kind == "i"


def test_compute_rfm_gross_mode_does_not_net_returns() -> None:
    rfm = ra.compute_rfm(_tiny_transactions(), net_returns=False).set_index("CustomerID")
    assert rfm.loc["C1", "Monetary"] == pytest.approx(30.0)
    assert rfm.loc["C4", "Monetary"] == pytest.approx(5.0)
    # Recency and Frequency are always based on positive-quantity invoices.
    assert rfm.loc["C1", "Recency"] == 6
    assert rfm.loc["C1", "Frequency"] == 2


def test_compute_rfm_rejects_empty_sales() -> None:
    empty = _tiny_transactions().iloc[0:0]
    with pytest.raises(ValueError, match="positive sales"):
        ra.compute_rfm(empty)


def test_score_rfm_excludes_non_positive_monetary() -> None:
    rfm_all = ra.compute_rfm(_tiny_transactions(), net_returns=True)
    scored = ra.score_rfm(rfm_all, min_monetary=0.0)
    assert set(scored["CustomerID"]) == {"C1", "C2", "C3"}
    assert "C4" not in set(scored["CustomerID"])
    for col in ["R_score", "F_score", "M_score"]:
        assert scored[col].between(1, 5).all()
        assert pd.api.types.is_integer_dtype(scored[col])

    scored_idx = scored.set_index("CustomerID")
    assert scored_idx.loc["C1", "R_score"] == 2
    assert scored_idx.loc["C1", "F_score"] == 5
    assert scored_idx.loc["C1", "M_score"] == 2
    assert scored_idx.loc["C2", "R_score"] == 4
    assert scored_idx.loc["C2", "F_score"] == 5
    assert scored_idx.loc["C2", "M_score"] == 4
    assert scored_idx.loc["C3", "R_score"] == 1
    assert scored_idx.loc["C3", "F_score"] == 2
    assert scored_idx.loc["C3", "M_score"] == 5
    assert scored_idx.loc["C2", "RFM_Score"] == "454"


def test_score_metric_ties_are_deterministic_and_order_independent() -> None:
    values = pd.Series([10, 20, 20, 30, 40, 50, 60], name="x")
    ascending = ra.score_metric(values, higher_is_better=True)
    descending = ra.score_metric(values, higher_is_better=False)

    assert ascending.between(1, 5).all()
    assert descending.between(1, 5).all()
    assert ascending.is_monotonic_increasing
    assert descending.is_monotonic_decreasing
    assert ascending.loc[1] == ascending.loc[2]  # tied inputs get identical scores
    assert descending.loc[1] == descending.loc[2]

    shuffled = values.sample(frac=1.0, random_state=42)
    asc_shuffled = ra.score_metric(shuffled, higher_is_better=True)
    desc_shuffled = ra.score_metric(shuffled, higher_is_better=False)
    mapping = dict(zip(values, ascending))
    assert all(mapping[value] == score for value, score in zip(shuffled, asc_shuffled))
    mapping_desc = dict(zip(values, descending))
    assert all(mapping_desc[value] == score for value, score in zip(shuffled, desc_shuffled))
    assert ra.score_metric(pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])).eq(3).all()


def test_segment_rules_are_exhaustive_exclusive_and_have_no_others() -> None:
    seen: dict[tuple[int, int, int], str] = {}
    for r in range(1, 6):
        for f in range(1, 6):
            for m in range(1, 6):
                segment = ra.segment_from_scores(r, f, m)
                assert segment in EXPECTED_SEGMENTS
                assert segment != "Others"
                seen[(r, f, m)] = segment

    assert len(seen) == 125
    assert set(seen.values()) == EXPECTED_SEGMENTS  # every segment is reachable

    assert seen[(5, 5, 5)] == "Champions"
    assert seen[(4, 4, 4)] == "Champions"
    assert seen[(3, 3, 3)] == "Loyal Customers"
    assert seen[(4, 3, 3)] == "Loyal Customers"
    assert seen[(2, 5, 5)] == "Can't Lose Them"
    assert seen[(1, 1, 4)] == "Can't Lose Them"
    assert seen[(2, 5, 3)] == "At Risk"
    assert seen[(1, 1, 3)] == "At Risk"
    assert seen[(1, 1, 1)] == "Hibernating"
    assert seen[(2, 2, 2)] == "Hibernating"
    assert seen[(3, 1, 3)] == "Promising"
    assert seen[(5, 2, 5)] == "Promising"
    assert seen[(5, 1, 1)] == "New Customers"
    assert seen[(4, 2, 2)] == "New Customers"
    assert seen[(4, 4, 3)] == "Loyal Customers"
    assert seen[(4, 5, 2)] == "Need Attention"
    assert seen[(5, 5, 1)] == "Need Attention"

    for invalid in [(0, 3, 3), (3, 6, 3), (3, 3, 0), (3.5, 3, 3)]:
        with pytest.raises(ValueError):
            ra.segment_from_scores(*invalid)


# ---------------------------------------------------------------------------
# Full-data regression tests
# ---------------------------------------------------------------------------
def test_scored_population_and_segment_totals(scored: pd.DataFrame) -> None:
    assert len(scored) == 496
    assert set(scored["Segment"]) == EXPECTED_SEGMENTS
    assert "Others" not in set(scored["Segment"])
    assert scored["CustomerID"].is_unique
    assert scored["Monetary"].gt(0).all()
    assert scored["Monetary"].sum() == pytest.approx(3_990_724.77, abs=0.01)

    counts = scored["Segment"].value_counts().to_dict()
    assert counts == {
        "Loyal Customers": 81,
        "Champions": 77,
        "Hibernating": 77,
        "Need Attention": 70,
        "Can't Lose Them": 67,
        "New Customers": 51,
        "At Risk": 42,
        "Promising": 31,
    }

    summary = ra.segment_summary(scored)
    assert summary["CustomerSharePct"].sum() == pytest.approx(100.0, abs=0.05)
    assert summary["RevenueSharePct"].sum() == pytest.approx(100.0, abs=0.05)
    assert summary["NetRevenue"].sum() == pytest.approx(3_990_724.77, abs=0.01)

    top2 = summary.loc[summary["Segment"].isin(["Champions", "Loyal Customers"])]
    assert top2["CustomerCount"].sum() == 158
    assert top2["CustomerSharePct"].sum() == pytest.approx(31.85, abs=0.01)
    assert top2["NetRevenue"].sum() == pytest.approx(1_746_898.76, abs=0.01)
    assert top2["RevenueSharePct"].sum() == pytest.approx(43.77, abs=0.01)

    pool = summary.loc[summary["Segment"].isin(["Can't Lose Them", "At Risk"])]
    assert pool["CustomerCount"].sum() == 109
    assert pool["CustomerSharePct"].sum() == pytest.approx(21.98, abs=0.01)
    assert pool["NetRevenue"].sum() == pytest.approx(1_101_173.12, abs=0.01)
    assert pool["RevenueSharePct"].sum() == pytest.approx(27.60, abs=0.01)  # rounded segment shares


def test_real_data_has_returns_netted_and_four_customers_excluded(scored: pd.DataFrame, cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    clean_df, _ = cleaned
    rfm_all = ra.compute_rfm(clean_df, net_returns=True)
    assert len(rfm_all) == 500
    excluded = rfm_all.loc[rfm_all["Monetary"] <= 0]
    assert len(excluded) == 4
    assert set(excluded["CustomerID"]) == {"CUST-0192", "CUST-0209", "CUST-0437", "CUST-0442"}
    assert excluded["Monetary"].sum() == pytest.approx(-2_161.99, abs=0.01)
    assert set(scored["CustomerID"]) == set(rfm_all.loc[rfm_all["Monetary"] > 0, "CustomerID"])
    # Four excluded customers apart, the 496 scored customers make up the difference.
    assert rfm_all["Monetary"].sum() == pytest.approx(3_988_562.78, abs=0.01)
    assert rfm_all["Monetary"].sum() - excluded["Monetary"].sum() == pytest.approx(scored["Monetary"].sum(), abs=0.01)


def test_category_mapping_covers_products(cleaned: tuple[pd.DataFrame, list[str]]) -> None:
    clean_df, _ = cleaned
    assert len(ra.CATEGORY_MAP) == 10
    assert set(clean_df["Product"]) == set(ra.CATEGORY_MAP)
    assert len(set(ra.CATEGORY_MAP.values())) == 6
    cat = clean_df["Product"].map(ra.CATEGORY_MAP)
    assert cat.notna().all()
    category_revenue = clean_df.assign(Category=cat).groupby("Category")["TotalPrice"].sum()
    assert category_revenue.sum() == pytest.approx(3_988_562.78, abs=0.01)
    assert category_revenue.min() > 0


def test_statistical_tests_are_reported_with_effect_sizes(scored: pd.DataFrame) -> None:
    tests = ra.statistical_tests(scored)
    assert len(tests) == 4
    assert {"Test", "GroupA", "GroupB", "p_value", "cliffs_delta"}.issubset(tests.columns)
    assert tests["p_value"].notna().all()
    assert tests["p_value"].lt(0.05).all()
    assert tests["cliffs_delta"].between(-1, 1).all()

    monetary = tests.loc[tests["Metric"] == "Monetary"].iloc[0]
    assert monetary["p_value"] == pytest.approx(4.23e-12, rel=1e-2)
    assert monetary["cliffs_delta"] == pytest.approx(0.639, abs=0.002)
    recency = tests.loc[tests["Metric"] == "Recency"].iloc[0]
    assert recency["cliffs_delta"] < 0
    ret = tests.loc[tests["Metric"] == "ReturnRate"].iloc[0]
    assert ret["p_value"] == pytest.approx(0.000367, rel=1e-2)
    assert ret["cliffs_delta"] == pytest.approx(-0.206, abs=0.002)


def test_sensitivity_analysis_scenarios(raw: pd.DataFrame, scored: pd.DataFrame) -> None:
    sens = ra.sensitivity_analysis(raw).set_index("Scenario")
    assert len(sens) == 7
    assert sens.index[0].startswith("Primary")
    primary = sens.iloc[0]
    assert primary["CustomersScored"] == 496
    assert primary["NetRevenue"] == pytest.approx(3_990_724.77, abs=0.01)
    assert primary["Top2RevenueSharePct"] == pytest.approx(43.77, abs=0.01)
    assert primary["AtRiskPoolRevenue"] == pytest.approx(1_101_173.12, abs=0.01)
    assert primary["SameSegmentAsPrimaryPct"] == pytest.approx(100.0)

    # The synthetic fixture has no non-product lines, so adding them changes nothing.
    include_np = sens.loc[sens.index.str.startswith("Include non-product")]
    assert include_np["CustomersScored"].iloc[0] == 496
    assert include_np["NetRevenue"].iloc[0] == pytest.approx(3_990_724.77, abs=0.01)
    assert include_np["SameSegmentAsPrimaryPct"].iloc[0] == pytest.approx(100.0)

    keep = sens.loc[sens.index.str.startswith("Keep 46")]
    cap = sens.loc[sens.index.str.startswith("Winsorize")]
    gross = sens.loc[sens.index.str.startswith("Ignore returns")]
    assert keep["NetRevenue"].iloc[0] > 19_000_000
    assert keep["NetRevenue"].iloc[0] > primary["NetRevenue"] * 4
    assert cap["NetRevenue"].iloc[0] - primary["NetRevenue"] == pytest.approx(918_272.70, abs=0.05)
    assert gross["CustomersScored"].iloc[0] == 500
    assert gross["NetRevenue"].iloc[0] == pytest.approx(4_195_598.90, abs=0.01)

    shifted = sens.loc[sens.index.str.startswith("Shift")]
    assert len(shifted) == 2
    assert shifted["AtRiskPoolCustomers"].iloc[0] > 109 > shifted["AtRiskPoolCustomers"].iloc[1]
    assert shifted["SameSegmentAsPrimaryPct"].between(80, 100).all()


def test_minimum_detectable_lift_and_sample_size_helper() -> None:
    mde_55 = ra.minimum_detectable_lift(0.10, 55)
    mde_54 = ra.minimum_detectable_lift(0.10, 54)
    assert mde_55 == pytest.approx(0.214, abs=0.002)
    assert mde_54 > mde_55
    # To detect a 10pp lift from a 10% baseline at 80% power needs ~199 per arm.
    assert ra.minimum_detectable_lift(0.10, 157) == pytest.approx(0.115, abs=0.002)
    assert ra.minimum_detectable_lift(0.10, 199) == pytest.approx(0.10, abs=0.003)


# ---------------------------------------------------------------------------
# Non-product exclusion, concentration and order-value break-even helpers
# ---------------------------------------------------------------------------
def test_non_product_lines_are_excluded_and_reported() -> None:
    raw = pd.DataFrame({
        "InvoiceNo": ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"],
        "StockCode": ["PROD-1", "POST", "DOT", "M", "23444", "23574", "SP1002", "D"],
        "Description": [
            "BLUE POLKA-DOT JUG", "POSTAGE", "DOTCOM POSTAGE", "Manual",
            "Next Day Carriage", "PACKING CHARGE", "KID'S CHALKBOARD/EASEL", "Discount",
        ],
        "Quantity": [2, 1, 1, 1, 1, 1, 3, 1],
        "InvoiceDate": pd.to_datetime(["2024-01-01"] * 8),
        "UnitPrice": [10.0, 5.0, 7.0, 100.0, 15.0, 5.0, 20.0, 1.0],
        "CustomerID": ["C1", "C1", "C1", "C2", "C3", "C3", "C4", "C5"],
        "Country": ["United Kingdom"] * 8,
    })

    audit = ra.non_product_audit(raw)
    assert audit["Rows"].sum() == 6
    assert set(audit["StockCode"]) == {"POST", "DOT", "M", "23444", "23574", "D"}
    assert audit.loc[audit["StockCode"] == "POST", "Rows"].iloc[0] == 1
    # A non-standard code that is a real product must not be excluded.
    assert "SP1002" not in set(audit["StockCode"])

    clean, log = ra.clean_data(raw, outlier_policy="drop")
    assert set(clean["StockCode"]) == {"PROD-1", "SP1002"}
    assert clean["TotalPrice"].sum() == pytest.approx(20.0 + 60.0)
    assert any("non-product adjustment rows" in entry for entry in log)
    assert any("net £133.00" in entry for entry in log)

    kept, kept_log = ra.clean_data(raw, outlier_policy="drop", exclude_non_product=False)
    assert len(kept) == len(clean) + 6
    assert kept["TotalPrice"].sum() == pytest.approx(80.0 + 5.0 + 7.0 + 100.0 + 15.0 + 5.0 + 1.0)
    assert any("Kept 6 non-product adjustment rows" in entry for entry in kept_log)

    kept["TotalPrice"] = kept["Quantity"] * kept["UnitPrice"]
    with pytest.raises(AssertionError, match="Non-product"):
        ra.validate_clean_data(kept)
    ra.validate_clean_data(kept, require_products_only=False)

    # The synthetic fixture has no non-product lines and reports that explicitly.
    synthetic = ra.load_data(TEST_DATA_PATH)
    assert ra.non_product_audit(synthetic).empty
    _, synthetic_log = ra.clean_data(synthetic)
    assert any("No non-product adjustment rows found" in entry for entry in synthetic_log)


def test_concentration_metrics_and_trimming_known_values() -> None:
    rfm = pd.DataFrame({
        "CustomerID": [f"C{i}" for i in range(1, 11)],
        "Monetary": [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        "Segment": [
            "Champions", "Champions", "At Risk", "At Risk",
            "Hibernating", "Hibernating", "Hibernating", "Hibernating",
            "Hibernating", "Hibernating",
        ],
    })
    conc = ra.concentration_metrics(rfm)
    assert conc["Customers"] == 10
    assert conc["NetRevenue"] == pytest.approx(55.0)
    assert conc["Top1PctCustomers"] == 1  # ceil(1% of 10) = 1
    assert conc["Top10PctCustomers"] == 1
    assert conc["Top10PctRevenueSharePct"] == pytest.approx(10 / 55 * 100, abs=0.01)
    assert conc["Top20PctRevenueSharePct"] == pytest.approx(19 / 55 * 100, abs=0.01)
    assert conc["Gini"] == pytest.approx(0.3, abs=1e-9)
    assert conc["HHI"] == pytest.approx(385 / 55**2 * 10000, abs=0.01)
    assert conc["CustomersFor50PctRevenue"] == 4
    assert conc["CustomersFor80PctRevenue"] == 6

    trimmed = ra.concentration_sensitivity(rfm, thresholds=(0.0, 0.1, 0.2)).set_index("TrimmedTopPct")
    assert trimmed.loc[0.0, "Top2RevenueSharePct"] == pytest.approx(19 / 55 * 100, abs=0.01)
    assert trimmed.loc[0.0, "PoolRevenueSharePct"] == pytest.approx(15 / 55 * 100, abs=0.01)
    assert trimmed.loc[10.0, "ExcludedCustomers"] == 1
    assert trimmed.loc[10.0, "RemainingRevenue"] == pytest.approx(45.0)
    assert trimmed.loc[10.0, "Top2Revenue"] == pytest.approx(9.0)
    assert trimmed.loc[10.0, "Top2RevenueSharePct"] == pytest.approx(9 / 45 * 100, abs=0.01)
    assert trimmed.loc[10.0, "PoolRevenueSharePct"] == pytest.approx(15 / 45 * 100, abs=0.01)
    assert trimmed.loc[20.0, "ExcludedCustomers"] == 2
    assert trimmed.loc[20.0, "Top2RevenueSharePct"] == pytest.approx(0.0)
    assert trimmed.loc[20.0, "PoolRevenueSharePct"] == pytest.approx(15 / 36 * 100, abs=0.01)

    by_seg = ra.segment_concentration(rfm).set_index("Segment")
    assert by_seg.loc["At Risk", "Top10PctRevenueSharePct"] == pytest.approx(8 / 15 * 100, abs=0.01)
    assert by_seg.loc["Champions", "Top10PctRevenueSharePct"] == pytest.approx(10 / 19 * 100, abs=0.01)
    assert by_seg.loc["Hibernating", "LargestCustomerRevenueSharePct"] == pytest.approx(6 / 21 * 100, abs=0.01)


def test_order_value_and_breakeven_helpers() -> None:
    df = _tiny_transactions()
    rfm_all = ra.compute_rfm(df, net_returns=True).assign(Segment="Test")
    values = ra.segment_order_values(df, rfm_all).set_index("Segment")
    # Net revenue 20 + 25 + 100 - 5 = 140 across 6 positive invoices.
    assert values.loc["Test", "Invoices"] == 6
    assert values.loc["Test", "NetRevenue"] == pytest.approx(140.0)
    assert values.loc["Test", "AvgNetOrderValue"] == pytest.approx(140 / 6, abs=0.01)
    # Gross invoice values: 20, 10, 15, 10, 100, 5 -> median 12.5; net/gross = 140/160.
    assert values.loc["Test", "MedianGrossOrderValue"] == pytest.approx(12.5)
    assert values.loc["Test", "MedianNetOrderValue"] == pytest.approx(12.5 * 140 / 160, abs=0.01)

    assert ra.breakeven_response_rate(50, 500) == pytest.approx(0.10)
    assert ra.breakeven_response_rate(50, 500, margin=0.30) == pytest.approx(1 / 3)
    assert ra.breakeven_response_rate(0, 500) == pytest.approx(0.0)
    assert ra.breakeven_margin_at_response(50, 500, 0.15) == pytest.approx(50 / 75)
    assert ra.breakeven_margin_at_response(30, 300, 0.10) == pytest.approx(1.0)
    for bad_margin in (0.0, -0.1, 1.1):
        with pytest.raises(ValueError, match="margin"):
            ra.breakeven_response_rate(50, 500, margin=bad_margin)
    with pytest.raises(ValueError, match="expected_order_value"):
        ra.breakeven_response_rate(50, 0)
    with pytest.raises(ValueError, match="cost_per_customer"):
        ra.breakeven_response_rate(-1, 500)

    grid = ra.breakeven_sensitivity(50, 500, margins=(1.0, 0.3), aov_multipliers=(0.5, 1.0))
    assert len(grid) == 4
    row = grid.set_index(["AOVMultiplier", "Margin"])
    assert row.loc[(1.0, 1.0), "BreakevenResponsePct"] == pytest.approx(10.0)
    assert row.loc[(1.0, 0.3), "BreakevenResponsePct"] == pytest.approx(100 / 3, abs=0.01)
    assert row.loc[(0.5, 0.3), "BreakevenResponsePct"] == pytest.approx(200 / 3, abs=0.01)
    assert row.loc[(1.0, 1.0), "RequiredOrdersPer1000Treated"] == pytest.approx(100.0)
    with pytest.raises(ValueError, match="aov_multipliers"):
        ra.breakeven_sensitivity(50, 500, aov_multipliers=(0.0,))

"""
RFM (Recency, Frequency, Monetary) Customer Segmentation — analysis module.

The headline analysis runs on the real UCI Online Retail II dataset
(Chen, 2012; 1,067,371 transaction lines across 2009-12-01 to 2011-12-09).
A synthetic generator in ``src/generate_data.py`` provides deterministic test
data in ``data/test_data/`` for the unit and regression test suite.

Cleaning rules (the non-product exclusion, outlier and returns rules are
shared with the companion cohort repository,
https://github.com/alirezz2030/cohort-customer-analysis):
* missing CustomerID rows are dropped;
* exact duplicates and non-positive UnitPrice rows are dropped;
* missing descriptions are labelled UNKNOWN for grouping only;
* non-product adjustment / service lines (POST, DOT, M, D, C2, BANK CHARGES,
  manual adjustments, test products, "Next Day Carriage", "Packing Charge",
  etc.) are excluded from the primary product/RFM analysis and quantified by
  ``non_product_audit``; pass ``exclude_non_product=False`` to keep them for
  sensitivity checks only;
* extreme outlier rows (above BOTH 3 x IQR upper fences on product sales
  lines for Quantity and UnitPrice) are excluded from the primary analysis;
* return / cancellation lines (InvoiceNo starts with "C" or Quantity < 0) are
  kept with positive UnitPrice and netted against customer Monetary, while
  Recency and Frequency use positive sales invoices only.

Public functions
----------------
load_data, inspect_data, outlier_audit, validate_clean_data, clean_data,
non_product_audit
compute_rfm, score_rfm, segment_from_scores, segment_customers,
segment_summary, statistical_tests, sensitivity_analysis
concentration_metrics, concentration_sensitivity, segment_concentration,
segment_order_values, breakeven_response_rate, breakeven_margin_at_response,
breakeven_sensitivity
assign_category, save_clean_data, save_cleaning_log, save_rfm,
save_segment_summary
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

OUTLIER_IQR_MULTIPLIER = 3.0
RETURN_INVOICE_PREFIX = "C"
SALES_REQUIRED_COLUMNS = {
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country",
}

# Non-merchandise StockCodes: postage, manual adjustments, carriage, discounts,
# bank charges, donations, tests and gift vouchers. They are not products, so
# leaving them in would inflate Frequency, Monetary and category totals.
NON_PRODUCT_CODES = frozenset({
    "POST", "DOT", "M", "D", "C2", "C3", "S", "B", "BANK CHARGES",
    "AMAZONFEE", "ADJUST", "ADJUST2", "CRUK", "PADS", "GIFT",
    "TEST001", "TEST002",
})
NON_PRODUCT_CODE_PREFIXES = ("GIFT_",)
# A few service lines carry ordinary 5-digit codes; match their exact
# (upper-case) descriptions rather than excluding the codes wholesale.
NON_PRODUCT_DESCRIPTIONS = frozenset({"NEXT DAY CARRIAGE", "PACKING CHARGE"})

# Explicit mapping used by the synthetic test file's 10 products.
CATEGORY_MAP: dict[str, str] = {
    "BLUE POLKA-DOT JUG": "Kitchen & Dining",
    "REGENCY CAKESTAND 3 TIER": "Kitchen & Dining",
    "GLASS STAR FROSTED T-LIGHT HOLDER": "Candles & Holders",
    "WHITE HANGING HEART T-LIGHT HOLDER": "Candles & Holders",
    "CREAM CUPID HEARTS COAT HANGER": "Home Decor",
    "WOODEN HEART ORNAMENT": "Home Decor",
    "JUMBO BAG RED RETROSPOT": "Bags & Storage",
    "KNITTED UNION FLAG HOT WATER BOTTLE": "Hot Water Bottles",
    "RED WOOLLY HOTTIE WHITE HOT WATER BOTTLE": "Hot Water Bottles",
    "STRAWBERRY BONBONS BOX": "Food & Treats",
}

# Keyword rules for real product descriptions (first match wins).
CATEGORY_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("Christmas & Seasonal", ("CHRISTMAS", "XMAS", "ADVENT", "SANTA", "REINDEER", "SNOW", "FROST", "NOEL", "EASTER", "HALLOWEEN")),
    ("Candles & Holders", ("T-LIGHT", "TEALIGHT", "CANDLE", "HOLDER", "LANTERN")),
    ("Bags & Storage", ("BAG", "BOX", "TIN", "CASE", "STORAGE", "SUITCASE", "BASKET")),
    ("Kitchen & Dining", ("MUG", "CUP", "PLATE", "BOWL", "JUG", "CUTLERY", "KITCHEN", "CAKE", "TEAPOT", "BOTTLE", "GLASS", "JAR", "CORKSCREW", "CUTTING", "FRYING", "TRAY", "KETTLE", "TEA ")),
    ("Toys & Games", ("TOY", "GAME", "DOLL", "PUZZLE", "PLAY", "SKIPPING", "SPACEBOY", "WOODEN")),
    ("Stationery & Craft", ("PEN ", "PENCIL", "NOTEBOOK", "CARD", "WRAP", "RIBBON", "STICKER", "PAPER", "CHALK", "PAINT", "CRAFT", "DRAWING", "COLOUR")),
    ("Garden & Outdoor", ("GARDEN", "PLANT", "FLOWER", "WATERING", "BIRD", "SEED")),
    ("Home Decor", ("HEART", "DECOR", "ORNAMENT", "FRAME", "CLOCK", "SIGN", "MIRROR", "CUSHION", "DOORMAT", "RUG", "LAMP", "PHOTO", "LIGHT")),
]

SEGMENT_NAMES: list[str] = [
    "Champions",
    "Loyal Customers",
    "Can't Lose Them",
    "At Risk",
    "Promising",
    "New Customers",
    "Hibernating",
    "Need Attention",
]

SEGMENT_DEFINITIONS: dict[str, str] = {
    "Champions": "R >= 4 and F >= 4 and M >= 4",
    "Loyal Customers": "R >= 3 and F >= 3 and M >= 3 (and not Champions)",
    "Can't Lose Them": "R <= 2 and M >= 4",
    "At Risk": "R <= 2 and M == 3",
    "Promising": "R >= 3 and F <= 2 and M >= 3",
    "New Customers": "R >= 4 and F <= 2 and M <= 2",
    "Hibernating": "R <= 2 and F <= 2 and M <= 2",
    "Need Attention": "Every remaining R/F/M combination",
}


# ---------------------------------------------------------------------------
# Loading and inspection
# ---------------------------------------------------------------------------
def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Accept the UCI / mirror column names and return canonical names."""
    df = df.copy()
    rename = {
        "Invoice": "InvoiceNo",
        "Price": "UnitPrice",
        "Customer ID": "CustomerID",
        "CustomerID": "CustomerID",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    missing = SALES_REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def _is_cancellation(df: pd.DataFrame) -> pd.Series:
    """True for invoice numbers that begin with 'C' (cancelled invoices)."""
    return df["InvoiceNo"].astype("string").str.strip().str.upper().str.startswith(RETURN_INVOICE_PREFIX).fillna(False)


def _is_return(df: pd.DataFrame) -> pd.Series:
    """True for cancellation invoices or negative-quantity lines."""
    return _is_cancellation(df) | (df["Quantity"] < 0)


def _is_non_product(df: pd.DataFrame) -> pd.Series:
    """True for non-product adjustment/service/test lines (not merchandise)."""
    code = df["StockCode"].astype("string").str.strip().str.upper()
    desc = df["Description"].astype("string").str.strip().str.upper()
    return (
        code.isin(NON_PRODUCT_CODES)
        | code.str.startswith(NON_PRODUCT_CODE_PREFIXES, na=False)
        | desc.isin(NON_PRODUCT_DESCRIPTIONS)
    ).fillna(False).astype(bool)


def load_data(filepath: str | Path) -> pd.DataFrame:
    """Load a raw or cleaned Online Retail II CSV (or CSV.GZ)."""
    return pd.read_csv(
        filepath,
        parse_dates=["InvoiceDate"],
        dtype={"InvoiceNo": str, "StockCode": str, "CustomerID": str},
    ).pipe(_standardise_columns)


def inspect_data(df: pd.DataFrame) -> dict:
    """Return a data-quality summary of a raw or cleaned transaction table."""
    df = _standardise_columns(df)
    desc = df["Description"].astype("string").str.strip()
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "missing_description": int((df["Description"].isna() | desc.eq("")).sum()),
        "duplicates": int(df.duplicated().sum()),
        "negative_quantity": int((df["Quantity"] < 0).sum()),
        "cancelled_invoice_rows": int(_is_cancellation(df).sum()),
        "non_positive_price": int((df["UnitPrice"] <= 0).sum()),
        "date_range": (str(df["InvoiceDate"].min()), str(df["InvoiceDate"].max())),
    }


# ---------------------------------------------------------------------------
# Outliers and cleaning
# ---------------------------------------------------------------------------
def outlier_audit(df: pd.DataFrame) -> dict:
    """
    Flag extreme rows using 3 x IQR upper fences on positive sales lines.

    Fences are computed on positive-quantity, non-cancelled sales lines with
    positive UnitPrice. A row is flagged only when it exceeds BOTH the
    Quantity upper fence and the UnitPrice upper fence. Requiring both fields
    keeps ordinary large-quantity or high-price orders out of the mask while
    still catching data-entry anomalies where both fields are extreme; it is
    the same rule used in the companion cohort repository.
    """
    pos = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0) & ~_is_cancellation(df)]
    q1, q3 = pos["Quantity"].quantile([0.25, 0.75])
    p1, p3 = pos["UnitPrice"].quantile([0.25, 0.75])
    q_iqr, p_iqr = q3 - q1, p3 - p1
    q_hi = q3 + OUTLIER_IQR_MULTIPLIER * q_iqr
    p_hi = p3 + OUTLIER_IQR_MULTIPLIER * p_iqr

    q_mask = df["Quantity"] > q_hi
    p_mask = df["UnitPrice"] > p_hi
    mask = q_mask & p_mask
    flagged = df.loc[mask]
    value = float((flagged["Quantity"] * flagged["UnitPrice"]).sum())
    gross = float((pos["Quantity"] * pos["UnitPrice"]).sum())
    normal = pos.loc[~mask.loc[pos.index]]
    return {
        "mask": mask,
        "q1": float(q1), "q3": float(q3),
        "q_upper": float(q_hi), "p1": float(p1), "p3": float(p3),
        "p_upper": float(p_hi),
        "n": int(mask.sum()),
        "n_qty_only": int((q_mask & ~p_mask).sum()),
        "n_price_only": int((p_mask & ~q_mask).sum()),
        "n_both": int((q_mask & p_mask).sum()),
        "qty_min": float(flagged["Quantity"].min()) if len(flagged) else np.nan,
        "qty_max": float(flagged["Quantity"].max()) if len(flagged) else np.nan,
        "price_min": float(flagged["UnitPrice"].min()) if len(flagged) else np.nan,
        "price_max": float(flagged["UnitPrice"].max()) if len(flagged) else np.nan,
        "revenue": value,
        "gross_revenue": float(gross),
        "share_pct": float(value / gross * 100) if gross else 0.0,
        "normal_qty_min": float(normal["Quantity"].min()) if len(normal) else np.nan,
        "normal_qty_max": float(normal["Quantity"].max()) if len(normal) else np.nan,
        "normal_price_min": float(normal["UnitPrice"].min()) if len(normal) else np.nan,
        "normal_price_max": float(normal["UnitPrice"].max()) if len(normal) else np.nan,
    }


def validate_clean_data(df: pd.DataFrame, require_products_only: bool = True) -> None:
    """
    Raise AssertionError if a cleaned dataframe violates any contract.

    ``require_products_only`` is True for the primary analysis so non-product
    adjustment lines cannot silently reappear; pass False for the sensitivity
    frame built with ``clean_data(..., exclude_non_product=False)``.
    """
    required = {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice",
                "CustomerID", "Product", "TotalPrice"}
    missing_cols = required.difference(df.columns)
    assert not missing_cols, f"Missing required columns: {sorted(missing_cols)}"
    assert len(df) > 0, "Cleaned dataframe is empty"
    assert df["CustomerID"].notna().all(), "CustomerID contains missing values"
    assert df["CustomerID"].astype(str).str.strip().ne("").all(), "CustomerID contains blanks"
    assert not df.duplicated().any(), "Cleaned dataframe still contains duplicate rows"
    assert df["UnitPrice"].gt(0).all(), "UnitPrice must be > 0"
    assert df["Quantity"].ne(0).all(), "Quantity must be non-zero"
    assert pd.api.types.is_integer_dtype(df["Quantity"]), "Quantity must be integer"
    assert df["InvoiceDate"].notna().all(), "InvoiceDate contains missing values"
    assert df["Product"].notna().all() and df["Product"].str.len().gt(0).all(), "Product is missing"
    assert (df["Quantity"] > 0).any(), "No positive sales rows remain"
    assert np.allclose(
        df["TotalPrice"].to_numpy(dtype=float),
        (df["Quantity"] * df["UnitPrice"]).to_numpy(dtype=float),
    ), "TotalPrice does not equal Quantity * UnitPrice"
    returns = _is_return(df)
    assert (df.loc[returns, "TotalPrice"] <= 0).all(), "Return rows must have non-positive TotalPrice"
    assert (df.loc[~returns, "Quantity"] > 0).all(), "Non-return rows must have positive Quantity"
    if require_products_only and {"StockCode", "Description"}.issubset(df.columns):
        assert not _is_non_product(df).any(), "Non-product adjustment lines remain in cleaned data"


def _prepare_clean_transactions(df: pd.DataFrame, log: list[str] | None = None) -> pd.DataFrame:
    """
    Apply the pre-analysis cleaning steps (missing ID, text, duplicates, price).

    Shared by ``clean_data`` and ``non_product_audit`` so both use exactly the
    same base population before the non-product exclusion.
    """
    df = _standardise_columns(df)
    if log is not None:
        log.append(f"Loaded raw data: {len(df):,} rows, {df.shape[1]} columns")

    # 1. Missing CustomerID
    before = len(df)
    df["CustomerID"] = df["CustomerID"].astype("string").str.strip()
    missing_mask = df["CustomerID"].isna() | df["CustomerID"].eq("")
    df = df.loc[~missing_mask].copy()
    if log is not None:
        log.append(f"Dropped {before - len(df):,} rows with missing CustomerID")

    # 2. Text normalisation (strip only; preserve Description casing)
    for col in ["InvoiceNo", "StockCode", "Description", "Country"]:
        df[col] = df[col].astype("string").str.strip()
    desc = df["Description"]
    missing_desc = desc.isna() | desc.eq("")
    n_missing_desc = int(missing_desc.sum())
    df["Description"] = desc.mask(missing_desc, "UNKNOWN")
    df["Country"] = df["Country"].mask(df["Country"].isna() | df["Country"].eq(""), "UNKNOWN")
    df["Product"] = df["Description"].str.upper()
    if log is not None:
        log.append(
            f"Stripped text fields; labelled {n_missing_desc:,} missing/blank descriptions as UNKNOWN "
            "for grouping (original Description preserved, no title-casing)"
        )

    # 3. Exact duplicates
    before = len(df)
    df = df.drop_duplicates().copy()
    if log is not None:
        log.append(f"Removed {before - len(df):,} exact duplicate rows")

    # 4. Zero quantities and non-positive prices
    before = len(df)
    zero_qty = df["Quantity"] == 0
    df = df.loc[~zero_qty].copy()
    if log is not None:
        log.append(f"Removed {before - len(df):,} rows with Quantity == 0")
    n_zero = int((df["UnitPrice"] == 0).sum())
    n_neg = int((df["UnitPrice"] < 0).sum())
    df = df.loc[df["UnitPrice"] > 0].copy()
    if log is not None:
        log.append(
            f"Removed {n_zero + n_neg:,} rows with non-positive UnitPrice "
            f"({n_zero:,} zero, {n_neg:,} negative)"
        )
    return df


def clean_data(
    df: pd.DataFrame,
    outlier_policy: Literal["drop", "keep", "cap"] = "drop",
    exclude_non_product: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Clean raw transactions and return ``(cleaned_df, cleaning_log)``.

    Rules
    -----
    1. Drop rows with missing CustomerID.
    2. Strip text fields; missing/blank Description becomes UNKNOWN for
       grouping. Original Description casing is preserved; Product is an
       upper-case grouping key.
    3. Drop exact duplicate rows.
    4. Drop rows with Quantity == 0 or UnitPrice <= 0.
    5. Exclude non-product adjustment/service/test lines (POST, DOT, M, D,
       C2, BANK CHARGES, manual adjustments, "Next Day Carriage", "Packing
       Charge", etc.) so they cannot inflate Frequency, Monetary, category
       shares or segment membership. Set ``exclude_non_product=False`` to keep
       them for sensitivity checks only.
    6. Audit extreme outliers on positive product sales lines with 3 x IQR
       upper fences; flag rows above BOTH fences. Primary policy is "drop";
       "keep" and "cap" are sensitivity checks only.
    7. Keep return / cancellation lines (InvoiceNo starts with "C" or
       Quantity < 0) with positive UnitPrice and net them in revenue.
    8. TotalPrice = Quantity * UnitPrice (Quantity stays integer) and validate.

    The non-product exclusion, outlier and returns rules are shared with the
    companion cohort repository so both product analyses use the same base.
    """
    if outlier_policy not in {"drop", "keep", "cap"}:
        raise ValueError("outlier_policy must be 'drop', 'keep' or 'cap'")

    def signed_money(value: float) -> str:
        return f"{'-' if value < 0 else ''}£{abs(value):,.2f}"

    log: list[str] = []
    df = _prepare_clean_transactions(df, log)

    # 5. Non-product adjustment / service / test lines
    non_product_mask = _is_non_product(df)
    n_non_product = int(non_product_mask.sum())
    if n_non_product:
        np_rows = df.loc[non_product_mask]
        np_value = np_rows["Quantity"].mul(np_rows["UnitPrice"])
        np_sales = int((np_rows["Quantity"] > 0).sum())
        np_return_rows = int((np_rows["Quantity"] < 0).sum())
        np_gross = float(np_value[np_rows["Quantity"] > 0].sum())
        np_returns = float(np_value[np_rows["Quantity"] < 0].sum())
        np_net = float(np_value.sum())
        np_codes = sorted(
            np_rows["StockCode"].astype("string").str.strip().str.upper().dropna().unique()
        )
        np_code_text = ", ".join(np_codes)
        if exclude_non_product:
            df = df.loc[~non_product_mask].copy()
            log.append(
                f"Excluded {n_non_product:,} non-product adjustment rows ({np_sales:,} sales lines, "
                f"{np_return_rows:,} return lines; codes: {np_code_text}) carrying gross "
                f"£{np_gross:,.2f}, returns {signed_money(np_returns)} and net {signed_money(np_net)}; "
                "these are postage, carriage, manual adjustments, discounts, charges, donations and "
                "test entries, not merchandise"
            )
        else:
            log.append(
                f"Kept {n_non_product:,} non-product adjustment rows as a sensitivity check "
                f"(codes: {np_code_text}); they carry gross £{np_gross:,.2f}, returns "
                f"{signed_money(np_returns)} and net {signed_money(np_net)} and are not merchandise"
            )
    else:
        log.append("No non-product adjustment rows found (non-product exclusion has no effect)")

    # 6. Outlier audit / policy (positive product sales lines only)
    audit = outlier_audit(df)
    log.append(
        "Outlier audit (3xIQR upper fences on positive product sales; flag only rows above BOTH): "
        f"Quantity > {audit['q_upper']:,.0f}, UnitPrice > £{audit['p_upper']:,.2f}; "
        f"flagged {audit['n']:,} rows ({audit['n_qty_only']:,} quantity-only, "
        f"{audit['n_price_only']:,} price-only, {audit['n_both']:,} both): "
        f"Quantity {audit['qty_min']:,.0f}-{audit['qty_max']:,.0f} and "
        f"UnitPrice £{audit['price_min']:,.2f}-£{audit['price_max']:,.2f}, versus "
        f"non-flagged sales ranges {audit['normal_qty_min']:,.0f}-{audit['normal_qty_max']:,.0f} units and "
        f"£{audit['normal_price_min']:,.2f}-£{audit['normal_price_max']:,.2f}. "
        f"These {audit['n']:,} rows carry £{audit['revenue']:,.2f} "
        f"({audit['share_pct']:.3f}% of gross product sales value)."
    )
    if outlier_policy == "drop":
        df = df.loc[~audit["mask"]].copy()
        log.append(
            f"Excluded {audit['n']:,} extreme outlier rows as data-entry anomalies "
            "from the primary analysis (see sensitivity checks)"
        )
    elif outlier_policy == "cap":
        df.loc[df["Quantity"] > audit["q_upper"], "Quantity"] = audit["q_upper"]
        df.loc[df["UnitPrice"] > audit["p_upper"], "UnitPrice"] = audit["p_upper"]
        # Capping can make two previously different rows identical; drop those
        # duplicates so the sensitivity frame still satisfies the clean contract.
        before_cap_dedupe = len(df)
        df = df.drop_duplicates().copy()
        log.append(
            f"Capped {audit['n']:,} outlier rows at the upper fences "
            f"(Quantity {audit['q_upper']:,.0f}, UnitPrice £{audit['p_upper']:,.2f}); "
            f"dropped {before_cap_dedupe - len(df):,} duplicate rows created by capping; "
            "sensitivity only — capping fabricates revenue"
        )
    else:
        log.append(
            f"Kept {audit['n']:,} extreme outlier rows (treated as valid wholesale orders)"
        )

    # 7. Returns are KEPT and netted later
    returns = _is_return(df)
    n_returns = int(returns.sum())
    n_cancelled = int(_is_cancellation(df).sum())
    return_value = float(df.loc[returns, "Quantity"].mul(df.loc[returns, "UnitPrice"]).sum())
    log.append(
        f"Kept {n_returns:,} return/cancellation lines ({n_cancelled:,} with a 'C' invoice number) "
        f"with positive UnitPrice (total -£{abs(return_value):,.2f}); returns are netted against "
        "customer Monetary, while Frequency and Recency use positive sales invoices only"
    )

    # 8. Total price and contract checks
    df["Quantity"] = df["Quantity"].astype(int)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    log.append("Calculated TotalPrice = Quantity * UnitPrice (Quantity kept as integer)")
    validate_clean_data(df, require_products_only=exclude_non_product)

    sales = df[(df["Quantity"] > 0) & ~_is_cancellation(df)]
    log.append(
        f"Final cleaned dataset: {len(df):,} rows ({len(sales):,} sales lines, "
        f"{n_returns:,} return lines), {df['CustomerID'].nunique():,} customers, "
        f"{df['Product'].nunique():,} products, net revenue £{df['TotalPrice'].sum():,.2f}"
    )
    log.append(
        "Validation passed: no missing IDs, no duplicates, UnitPrice > 0, Quantity != 0, "
        "TotalPrice exact, return rows have non-positive TotalPrice"
    )
    return df, log


def non_product_audit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise non-product adjustment lines removed by ``clean_data``.

    Applies the same pre-analysis steps as ``clean_data`` (missing ID, text
    normalisation, duplicates, non-positive prices) and then groups every
    non-product line by StockCode. One row per code with rows, sales/return
    line counts, gross/returns/net value and distinct customers. In the primary
    analysis these rows are excluded before the outlier audit and RFM; with
    ``exclude_non_product=False`` they would be kept for sensitivity only.
    """
    prepared = _prepare_clean_transactions(df, log=None)
    mask = _is_non_product(prepared)
    ex = prepared.loc[mask].copy()
    columns = [
        "StockCode", "Description", "Rows", "SalesRows", "ReturnRows",
        "GrossValue", "ReturnsValue", "NetValue", "Customers",
    ]
    if ex.empty:
        return pd.DataFrame(columns=columns)
    ex["StockCodeKey"] = ex["StockCode"].astype("string").str.strip().str.upper()
    ex["LineValue"] = ex["Quantity"].mul(ex["UnitPrice"])
    summary = (
        ex.groupby("StockCodeKey", sort=False)
        .agg(
            Description=("Description", lambda s: " | ".join(sorted(set(s.astype(str)))[:4])),
            Rows=("Quantity", "size"),
            SalesRows=("Quantity", lambda s: int((s > 0).sum())),
            ReturnRows=("Quantity", lambda s: int((s < 0).sum())),
            GrossValue=("LineValue", lambda s: float(s[s > 0].sum())),
            ReturnsValue=("LineValue", lambda s: float(s[s < 0].sum())),
            NetValue=("LineValue", "sum"),
            Customers=("CustomerID", "nunique"),
        )
        .reset_index()
        .rename(columns={"StockCodeKey": "StockCode"})
        .sort_values(["Rows", "StockCode"], ascending=[False, True])
        .reset_index(drop=True)
    )
    summary[["GrossValue", "ReturnsValue", "NetValue"]] = summary[
        ["GrossValue", "ReturnsValue", "NetValue"]
    ].round(2)
    return summary[columns]


# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------
def assign_category(products: pd.Series) -> pd.Series:
    """Map product keys to business categories (explicit map or keyword rules)."""
    products = products.astype("string")
    if products.isin(CATEGORY_MAP).all():
        return products.map(CATEGORY_MAP)
    out = pd.Series("Other / Uncategorised", index=products.index, dtype="object")
    upper = products.fillna("").str.upper()
    for category, keywords in CATEGORY_RULES:
        hit = upper.str.contains("|".join(keywords), regex=True)
        out = out.mask((out == "Other / Uncategorised") & hit, category)
    return out


# ---------------------------------------------------------------------------
# RFM metrics and scoring
# ---------------------------------------------------------------------------
def compute_rfm(df: pd.DataFrame, net_returns: bool = True) -> pd.DataFrame:
    """
    Compute Recency, Frequency and Monetary for every customer with a sale.

    - Recency: days from the reference date (day after the latest positive sale
      in the data) to the customer's latest positive-quantity, non-cancelled
      invoice.
    - Frequency: number of distinct positive-quantity, non-cancelled invoices.
    - Monetary: net revenue = positive sales + negative returns when
      ``net_returns=True`` (default); otherwise gross sales only.
    """
    pos = df[(df["Quantity"] > 0) & ~_is_cancellation(df)]
    if pos.empty:
        raise ValueError("Cannot compute RFM without positive sales rows")
    reference_date = pos["InvoiceDate"].max() + pd.Timedelta(days=1)

    pos_group = pos.groupby("CustomerID")
    rfm = pd.DataFrame({
        "Recency": (reference_date - pos_group["InvoiceDate"].max()).dt.days,
        "Frequency": pos_group["InvoiceNo"].nunique(),
    })
    rfm["GrossMonetary"] = pos_group["TotalPrice"].sum()
    returns = df.loc[_is_return(df)]
    returns_value = returns.groupby("CustomerID")["TotalPrice"].sum()
    rfm["ReturnsValue"] = returns_value.reindex(rfm.index).fillna(0.0)
    if net_returns:
        rfm["Monetary"] = rfm["GrossMonetary"] + rfm["ReturnsValue"]
    else:
        rfm["Monetary"] = rfm["GrossMonetary"]
    rfm["Recency"] = rfm["Recency"].astype(int)
    rfm["Frequency"] = rfm["Frequency"].astype(int)
    rfm.index.name = "CustomerID"
    return rfm.reset_index().sort_values("CustomerID").reset_index(drop=True)


def score_metric(series: pd.Series, higher_is_better: bool = True, n_bins: int = 5) -> pd.Series:
    """
    Score values 1..n_bins with a tie-safe percentile rank.

    ``rank(method="average", pct=True)`` gives equal values the same percentile,
    so the score depends only on the value, never on row order. Scores are
    ``ceil(percentile * n_bins)`` clipped to 1..n_bins; for
    ``higher_is_better=False`` (Recency) the scale is reversed.
    """
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    pct = series.rank(method="average", pct=True)
    bins = np.ceil(pct * n_bins).clip(1, n_bins).astype(int)
    if not higher_is_better:
        bins = n_bins + 1 - bins
    return bins


def score_rfm(rfm: pd.DataFrame, min_monetary: float = 0.0) -> pd.DataFrame:
    """
    Add R_score, F_score, M_score (1-5) and RFM_Score.

    Customers with Monetary <= ``min_monetary`` (non-positive after returns)
    are excluded from scoring and segmentation. Scores are computed on the
    remaining population.
    """
    scored = rfm.loc[rfm["Monetary"] > min_monetary].copy()
    scored["R_score"] = score_metric(scored["Recency"], higher_is_better=False)
    scored["F_score"] = score_metric(scored["Frequency"], higher_is_better=True)
    scored["M_score"] = score_metric(scored["Monetary"], higher_is_better=True)
    scored["RFM_Score"] = (
        scored["R_score"].astype(str)
        + scored["F_score"].astype(str)
        + scored["M_score"].astype(str)
    )
    return scored.reset_index(drop=True)


def segment_from_scores(r: int, f: int, m: int) -> str:
    """Map one R/F/M score triple (each 1..5) to exactly one segment."""
    for value in (r, f, m):
        if (
            isinstance(value, bool)
            or not np.isfinite(float(value))
            or float(value) != int(value)
            or int(value) not in (1, 2, 3, 4, 5)
        ):
            raise ValueError("R, F and M scores must each be integers from 1 to 5")
    r, f, m = int(r), int(f), int(m)
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3 and m >= 3:
        return "Loyal Customers"
    if r <= 2 and m >= 4:
        return "Can't Lose Them"
    if r <= 2 and m == 3:
        return "At Risk"
    if r <= 2 and f <= 2 and m <= 2:
        return "Hibernating"
    if r >= 3 and f <= 2 and m >= 3:
        return "Promising"
    if r >= 4 and f <= 2 and m <= 2:
        return "New Customers"
    return "Need Attention"


def segment_customers(rfm_scored: pd.DataFrame) -> pd.DataFrame:
    """Assign a segment to every scored customer using mutually exclusive rules."""
    rfm = rfm_scored.copy()
    rfm["Segment"] = [
        segment_from_scores(r, f, m)
        for r, f, m in zip(rfm["R_score"], rfm["F_score"], rfm["M_score"])
    ]
    unexpected = set(rfm["Segment"]).difference(SEGMENT_NAMES)
    assert not unexpected, f"Unexpected segments produced: {unexpected}"
    return rfm


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Aggregate customers, net revenue, shares and averages by segment."""
    summary = (
        rfm.groupby("Segment")
        .agg(
            CustomerCount=("CustomerID", "count"),
            NetRevenue=("Monetary", "sum"),
            AvgRecencyDays=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            MedianMonetary=("Monetary", "median"),
        )
        .reset_index()
    )
    summary["CustomerSharePct"] = (
        summary["CustomerCount"] / summary["CustomerCount"].sum() * 100
    )
    summary["RevenueSharePct"] = (
        summary["NetRevenue"] / summary["NetRevenue"].sum() * 100
    )
    summary = summary.sort_values("NetRevenue", ascending=False).reset_index(drop=True)
    num_cols = ["NetRevenue", "AvgRecencyDays", "AvgFrequency", "AvgMonetary",
                "MedianMonetary", "CustomerSharePct", "RevenueSharePct"]
    summary[num_cols] = summary[num_cols].round(2)
    return summary[
        ["Segment", "CustomerCount", "CustomerSharePct", "NetRevenue",
         "RevenueSharePct", "AvgRecencyDays", "AvgFrequency", "AvgMonetary",
         "MedianMonetary"]
    ]


def _gini(values: np.ndarray | pd.Series) -> float:
    """Gini coefficient for non-negative values (0 = equal, 1 = all in one)."""
    x = np.sort(np.asarray(values, dtype=float))
    x = x[np.isfinite(x)]
    n = len(x)
    total = x.sum()
    if n == 0 or total <= 0:
        return float("nan")
    idx = np.arange(1, n + 1, dtype=float)
    return float(2.0 * np.sum(idx * x) / (n * total) - (n + 1) / n)


def concentration_metrics(rfm: pd.DataFrame) -> dict:
    """
    Revenue concentration across scored customers.

    Top X% uses ``ceil(X% of customers)`` customers (at least one), ranked by
    Monetary. HHI is the Herfindahl-Hirschman index on 0-10,000 scale
    (sum of squared revenue shares x 10,000). ``CustomersFor50PctRevenue`` /
    ``CustomersFor80PctRevenue`` are the smallest counts whose cumulative
    revenue reaches 50% / 80% of the total.
    """
    revenue = rfm["Monetary"].astype(float)
    revenue = revenue[revenue > 0].sort_values(ascending=False)
    n = len(revenue)
    if n == 0:
        raise ValueError("concentration_metrics requires at least one positive Monetary value")
    values = revenue.to_numpy()
    total = float(values.sum())
    cumulative = np.cumsum(values)
    shares = values / total
    metrics: dict[str, float | int] = {"Customers": n, "NetRevenue": round(total, 2)}
    for pct in (1, 5, 10, 20):
        k = max(1, int(np.ceil(n * pct / 100)))
        metrics[f"Top{pct}PctCustomers"] = k
        metrics[f"Top{pct}PctRevenueSharePct"] = round(float(cumulative[k - 1] / total * 100), 2)
    metrics["Top1CustomerRevenueSharePct"] = round(float(shares[0] * 100), 2)
    metrics["Top10CustomersRevenueSharePct"] = round(float(shares[:10].sum() * 100), 2)
    metrics["Gini"] = round(_gini(values), 4)
    metrics["HHI"] = round(float(np.sum(shares ** 2) * 10000), 2)
    for frac, label in ((0.5, "50"), (0.8, "80")):
        k = min(int(np.searchsorted(cumulative, total * frac) + 1), n)
        metrics[f"CustomersFor{label}PctRevenue"] = k
        metrics[f"CustomersFor{label}PctSharePct"] = round(k / n * 100, 2)
    return metrics


def concentration_sensitivity(
    rfm: pd.DataFrame,
    thresholds: tuple[float, ...] = (0.0, 0.01, 0.05, 0.10),
) -> pd.DataFrame:
    """
    Segment revenue shares after trimming the globally largest customers.

    For each threshold, the top ``ceil(threshold x N)`` customers by Monetary
    are removed and the remaining revenue is re-aggregated by segment. The
    first row (0.0) is the untrimmed baseline. This shows how much of the
    headline top-2 vs at-risk-pool contrast depends on a handful of whales.
    """
    ordered = rfm.sort_values(["Monetary", "CustomerID"], ascending=[False, True]).reset_index(drop=True)
    n = len(ordered)
    if n == 0:
        raise ValueError("concentration_sensitivity requires at least one customer")
    total = float(ordered["Monetary"].sum())
    top2_names = ["Champions", "Loyal Customers"]
    pool_names = ["Can't Lose Them", "At Risk"]
    rows: list[dict] = []
    for threshold in thresholds:
        k = 0 if threshold <= 0 else max(1, int(np.ceil(n * threshold)))
        excluded = ordered.iloc[:k]
        remaining = ordered.iloc[k:]
        remaining_total = float(remaining["Monetary"].sum())
        top2 = remaining.loc[remaining["Segment"].isin(top2_names)]
        pool = remaining.loc[remaining["Segment"].isin(pool_names)]
        rows.append({
            "TrimmedTopPct": round(threshold * 100, 2),
            "ExcludedCustomers": k,
            "ExcludedRevenue": round(float(excluded["Monetary"].sum()), 2),
            "ExcludedRevenueSharePct": round(float(excluded["Monetary"].sum()) / total * 100, 2) if total else 0.0,
            "RemainingCustomers": len(remaining),
            "RemainingRevenue": round(remaining_total, 2),
            "Top2Customers": int(len(top2)),
            "Top2Revenue": round(float(top2["Monetary"].sum()), 2),
            "Top2RevenueSharePct": round(float(top2["Monetary"].sum()) / remaining_total * 100, 2) if remaining_total else 0.0,
            "PoolCustomers": int(len(pool)),
            "PoolRevenue": round(float(pool["Monetary"].sum()), 2),
            "PoolRevenueSharePct": round(float(pool["Monetary"].sum()) / remaining_total * 100, 2) if remaining_total else 0.0,
        })
    return pd.DataFrame(rows)


def segment_concentration(rfm: pd.DataFrame) -> pd.DataFrame:
    """Concentration within each segment (top 1%/10% shares, Gini, largest customer)."""
    rows: list[dict] = []
    for segment, group in rfm.groupby("Segment", sort=False):
        values = group["Monetary"].astype(float).sort_values(ascending=False).to_numpy()
        values = values[values > 0]
        n = len(values)
        if n == 0:
            continue
        total = values.sum()
        k1 = max(1, int(np.ceil(n * 0.01)))
        k10 = max(1, int(np.ceil(n * 0.10)))
        rows.append({
            "Segment": segment,
            "Customers": n,
            "NetRevenue": round(float(total), 2),
            "Top1PctCustomers": k1,
            "Top1PctRevenueSharePct": round(float(values[:k1].sum() / total * 100), 2),
            "Top10PctCustomers": k10,
            "Top10PctRevenueSharePct": round(float(values[:k10].sum() / total * 100), 2),
            "LargestCustomerRevenueSharePct": round(float(values[0] / total * 100), 2),
            "MedianMonetary": round(float(np.median(values)), 2),
            "MeanMonetary": round(float(np.mean(values)), 2),
            "Gini": round(_gini(values), 4),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("NetRevenue", ascending=False)
        .reset_index(drop=True)
    )


def segment_order_values(df: pd.DataFrame, rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Average and median net order value by RFM segment.

    Positive invoices are lines with Quantity > 0 on non-cancelled invoices,
    summed by (CustomerID, InvoiceNo). ``AvgNetOrderValue`` is segment net
    revenue divided by its positive invoices (order-weighted average net value
    of one order). ``MedianNetOrderValue`` is the median positive invoice value
    in the segment multiplied by the segment's net/gross revenue ratio; returns
    are not linked to original invoices, so that median is an approximation.
    """
    pos = df.loc[(df["Quantity"] > 0) & ~_is_cancellation(df)]
    invoices = (
        pos.groupby(["CustomerID", "InvoiceNo"], as_index=False)["TotalPrice"]
        .sum()
        .rename(columns={"TotalPrice": "OrderValue"})
    )
    segment = rfm[["CustomerID", "Segment"]]
    inv = invoices.merge(segment, on="CustomerID", how="inner")
    rows: list[dict] = []
    for seg_name, group in rfm.groupby("Segment", sort=False):
        net = float(group["Monetary"].sum())
        gross = float(group["GrossMonetary"].sum()) if "GrossMonetary" in group else float("nan")
        n_invoices = int(group["Frequency"].sum())
        net_ratio = net / gross if gross and gross > 0 else float("nan")
        inv_values = inv.loc[inv["Segment"] == seg_name, "OrderValue"]
        median_gross = float(inv_values.median()) if len(inv_values) else float("nan")
        median_net = median_gross * net_ratio if np.isfinite(net_ratio) and len(inv_values) else float("nan")
        rows.append({
            "Segment": seg_name,
            "Customers": int(len(group)),
            "Invoices": n_invoices,
            "NetRevenue": round(net, 2),
            "AvgNetOrderValue": round(net / n_invoices, 2) if n_invoices else float("nan"),
            "MedianGrossOrderValue": round(median_gross, 2) if np.isfinite(median_gross) else float("nan"),
            "MedianNetOrderValue": round(median_net, 2) if np.isfinite(median_net) else float("nan"),
            "NetToGrossRatio": round(net_ratio, 4) if np.isfinite(net_ratio) else float("nan"),
        })
    return pd.DataFrame(rows).sort_values("NetRevenue", ascending=False).reset_index(drop=True)


def breakeven_response_rate(
    cost_per_customer: float,
    expected_order_value: float,
    margin: float = 1.0,
) -> float:
    """
    Break-even incremental response rate (fraction) for a win-back campaign.

    Assumes each responding customer places one order worth
    ``expected_order_value`` (net of returns) at contribution ``margin``
    (0 < margin <= 1). The base is a per-order value, not a customer's
    multi-year trailing revenue.
    """
    if not 0 < margin <= 1:
        raise ValueError("margin must be in (0, 1]")
    if expected_order_value <= 0:
        raise ValueError("expected_order_value must be positive")
    if cost_per_customer < 0:
        raise ValueError("cost_per_customer must be non-negative")
    return float(cost_per_customer) / (float(margin) * float(expected_order_value))


def breakeven_margin_at_response(
    cost_per_customer: float,
    expected_order_value: float,
    response_rate: float,
) -> float:
    """
    Contribution margin (fraction) needed to break even at a planned response.

    Values above 1 mean the plan cannot break even even at a 100% margin.
    """
    if expected_order_value <= 0 or response_rate <= 0:
        return float("nan")
    return float(cost_per_customer) / (float(response_rate) * float(expected_order_value))


def breakeven_sensitivity(
    cost_per_customer: float,
    expected_order_value: float,
    margins: tuple[float, ...] = (1.0, 0.5, 0.3),
    aov_multipliers: tuple[float, ...] = (0.75, 1.0, 1.25),
) -> pd.DataFrame:
    """
    Grid of break-even incremental response rates across margin and order value.

    Each row applies ``breakeven_response_rate`` to one combination of assumed
    contribution margin (0 < margin <= 1) and multiplier on the observed
    average net order value. ``BreakevenResponsePct = rate * 100``. The base
    remains one incremental order per responding customer, never trailing
    multi-year revenue.
    """
    if expected_order_value <= 0:
        raise ValueError("expected_order_value must be positive")
    if cost_per_customer < 0:
        raise ValueError("cost_per_customer must be non-negative")
    rows: list[dict] = []
    for multiplier in aov_multipliers:
        if multiplier <= 0:
            raise ValueError("aov_multipliers must be positive")
        assumed_value = float(expected_order_value) * float(multiplier)
        for margin in margins:
            rate = breakeven_response_rate(cost_per_customer, assumed_value, margin=margin)
            rows.append({
                "CostPerCustomer": round(float(cost_per_customer), 2),
                "AOVMultiplier": round(float(multiplier), 2),
                "AssumedNetOrderValue": round(assumed_value, 2),
                "Margin": round(float(margin), 2),
                "BreakevenResponseRate": rate,
                "BreakevenResponsePct": round(rate * 100, 2),
                "RequiredOrdersPer1000Treated": round(rate * 1000, 1),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def _mann_whitney(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    res = mannwhitneyu(a, b, alternative="two-sided")
    cliffs_delta = 2 * res.statistic / (len(a) * len(b)) - 1
    return {
        "nA": len(a), "nB": len(b),
        "MeanA": a.mean(), "MeanB": b.mean(),
        "MedianA": a.median(), "MedianB": b.median(),
        "U": res.statistic, "p_value": res.pvalue, "cliffs_delta": cliffs_delta,
    }


def statistical_tests(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Mann-Whitney U tests reported in the notebook and README.

    The segment tests are descriptive: segments are defined from R/F/M scores,
    so significance confirms the scoring separates groups; it is not a causal
    or out-of-sample result. The return-rate test uses returns, which are not
    part of the R/F/M score definitions (only net Monetary uses them).
    """
    rows: list[dict] = []

    champions = rfm.loc[rfm["Segment"] == "Champions"]
    loyal = rfm.loc[rfm["Segment"] == "Loyal Customers"]
    notes = {
        "Monetary": "Two-sided Mann-Whitney; ranks are defined by scores, so this confirms separation rather than a causal effect.",
        "Frequency": "Two-sided Mann-Whitney; descriptive separation test.",
        "Recency": "Two-sided Mann-Whitney; descriptive separation test.",
    }
    for metric in ["Monetary", "Frequency", "Recency"]:
        stats = _mann_whitney(champions[metric], loyal[metric])
        rows.append({
            "Test": f"Champions vs Loyal Customers — {metric}",
            "Metric": metric,
            "GroupA": "Champions", "GroupB": "Loyal Customers",
            **stats, "Note": notes[metric],
        })

    work = rfm.copy()
    work["ReturnRate"] = work["ReturnsValue"].abs() / work["GrossMonetary"]
    high_value = work.loc[work["Segment"].isin(["Champions", "Loyal Customers"]), "ReturnRate"]
    low_value = work.loc[work["Segment"].isin(["Hibernating", "Need Attention"]), "ReturnRate"]
    stats = _mann_whitney(high_value, low_value)
    rows.append({
        "Test": "Return rate — Champions+Loyal vs Hibernating+Need Attention",
        "Metric": "ReturnRate",
        "GroupA": "Champions + Loyal Customers",
        "GroupB": "Hibernating + Need Attention",
        **stats,
        "Note": "Return rate = |ReturnsValue| / GrossMonetary per customer. Two-sided Mann-Whitney; returns affect net Monetary but not R/F scores.",
    })

    return pd.DataFrame(rows).round({
        "MeanA": 2, "MeanB": 2, "MedianA": 2, "MedianB": 2,
        "U": 1, "cliffs_delta": 3,
    })


def minimum_detectable_lift(p0: float, n_per_arm: int, alpha: float = 0.05,
                            power: float = 0.80) -> float:
    """Minimum absolute lift detectable in a two-proportion A/B test."""
    from scipy.stats import norm

    z_alpha = norm.ppf(1 - alpha / 2)
    z_power = norm.ppf(power)
    for p1 in np.linspace(p0 + 0.001, 0.99, 989):
        p_bar = (p0 + p1) / 2
        se0 = np.sqrt(2 * p_bar * (1 - p_bar) / n_per_arm)
        se1 = np.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n_per_arm)
        achieved = norm.cdf((abs(p1 - p0) - z_alpha * se0) / se1)
        if achieved >= power:
            return float(p1 - p0)
    return float("nan")


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------
def _shifted_scores(rfm: pd.DataFrame, shift: float) -> pd.DataFrame:
    """Score with quantile boundaries shifted by ``shift`` (e.g. +/-0.03)."""
    x = rfm.loc[rfm["Monetary"] > 0].copy()
    bins = [0.0, 0.2 + shift, 0.4 + shift, 0.6 + shift, 0.8 + shift, 1.0]
    pct = lambda s: s.rank(method="average", pct=True)
    bin_idx = lambda s: pd.cut(pct(s), bins=bins, labels=False, include_lowest=True).astype(int)
    x["R_score"] = 5 - bin_idx(x["Recency"])
    x["F_score"] = 1 + bin_idx(x["Frequency"])
    x["M_score"] = 1 + bin_idx(x["Monetary"])
    x["RFM_Score"] = x["R_score"].astype(str) + x["F_score"].astype(str) + x["M_score"].astype(str)
    return segment_customers(x)


def _scenario_row(name: str, rfm_seg: pd.DataFrame, primary: pd.DataFrame, note: str) -> dict:
    summary = segment_summary(rfm_seg)
    total_rev = summary["NetRevenue"].sum()
    top2 = summary.loc[summary["Segment"].isin(["Champions", "Loyal Customers"]), "NetRevenue"].sum()
    pool = summary.loc[summary["Segment"].isin(["Can't Lose Them", "At Risk"])]
    prim_seg = primary.set_index("CustomerID")["Segment"]
    cur_seg = rfm_seg.set_index("CustomerID")["Segment"]
    common = prim_seg.index.intersection(cur_seg.index)
    same_pct = (prim_seg.loc[common] == cur_seg.loc[common]).mean() * 100
    top_row = summary.sort_values("NetRevenue", ascending=False).iloc[0]
    return {
        "Scenario": name,
        "CustomersScored": int(len(rfm_seg)),
        "NetRevenue": round(float(total_rev), 2),
        "Top2RevenueSharePct": round(float(top2 / total_rev * 100), 2),
        "AtRiskPoolCustomers": int(pool["CustomerCount"].sum()),
        "AtRiskPoolRevenue": round(float(pool["NetRevenue"].sum()), 2),
        "AtRiskPoolRevenueSharePct": round(float(pool["NetRevenue"].sum() / total_rev * 100), 2),
        "TopSegment": top_row["Segment"],
        "SameSegmentAsPrimaryPct": round(float(same_pct), 1),
        "Note": note,
    }


def sensitivity_analysis(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Re-run scoring under alternative cleaning/scoring decisions and compare the
    headline shares.

    Primary config: exclude non-product adjustment lines, exclude flagged
    outliers, net returns and use quintile cut-offs.
    """
    primary_clean, _ = clean_data(raw, outlier_policy="drop")
    primary_rfm = score_rfm(compute_rfm(primary_clean, net_returns=True))
    primary = segment_customers(primary_rfm)

    keep_clean, _ = clean_data(raw, outlier_policy="keep")
    audit = outlier_audit(keep_clean)
    n_out = audit["n"]
    n_clipped = int(
        ((keep_clean["Quantity"] > audit["q_upper"]) | (keep_clean["UnitPrice"] > audit["p_upper"])).sum()
    )

    rows = [
        _scenario_row(
            f"Primary: exclude {n_out:,} extreme rows and non-product lines, net returns, quintile cut-offs",
            primary, primary, "Reported headline",
        )
    ]

    include_np_clean, _ = clean_data(raw, outlier_policy="drop", exclude_non_product=False)
    include_np = segment_customers(score_rfm(compute_rfm(include_np_clean, net_returns=True)))
    rows.append(_scenario_row(
        "Include non-product adjustment lines (old base)",
        include_np, primary,
        "Adds POST/DOT/manual/carriage/charges/test lines back into Frequency, Monetary and segment membership",
    ))

    keep = segment_customers(score_rfm(compute_rfm(keep_clean, net_returns=True)))
    rows.append(_scenario_row(
        f"Keep {n_out:,} extreme rows as valid wholesale orders", keep, primary,
        "Same rows treated as real orders; they can dominate revenue when both fields are extreme",
    ))

    cap_clean, _ = clean_data(raw, outlier_policy="cap")
    cap = segment_customers(score_rfm(compute_rfm(cap_clean, net_returns=True)))
    rows.append(_scenario_row(
        f"Winsorize at 3xIQR fences (old style; {n_clipped:,} rows clipped)",
        cap, primary,
        f"Capping clips every line above either fence ({n_clipped:,} rows vs {n_out:,} flagged on both); "
        "it changes revenue and is shown only as an old-style sensitivity",
    ))

    gross = segment_customers(score_rfm(compute_rfm(primary_clean, net_returns=False)))
    rows.append(_scenario_row(
        "Ignore returns (gross Monetary)", gross, primary,
        "Same clean rows as primary; returns not deducted",
    ))

    full_rfm = compute_rfm(primary_clean, net_returns=True)
    for shift in (-0.03, 0.03):
        alt = _shifted_scores(full_rfm, shift)
        rows.append(_scenario_row(
            f"Shift quantile cut-offs by {shift:+.2f} (primary = 0.00)", alt, primary,
            "Tests sensitivity of scores to arbitrary quintile boundaries",
        ))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Saving helpers
# ---------------------------------------------------------------------------
def save_clean_data(df: pd.DataFrame, filepath: str | Path) -> None:
    df.to_csv(filepath, index=False)


def save_cleaning_log(log: list[str], filepath: str | Path) -> None:
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("Data Cleaning Log\n")
        f.write("=" * 60 + "\n\n")
        for i, entry in enumerate(log, 1):
            f.write(f"{i}. {entry}\n")


def save_rfm(rfm: pd.DataFrame, filepath: str | Path) -> None:
    rfm.to_csv(filepath, index=False)


def save_segment_summary(summary: pd.DataFrame, filepath: str | Path) -> None:
    summary.to_csv(filepath, index=False)

# RFM Customer Segmentation — UCI Online Retail II

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python" alt="Python 3.14" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?style=for-the-badge&logo=jupyter" alt="Jupyter Notebook" />
  <img src="https://img.shields.io/badge/Data-UCI%20Online%20Retail%20II-green?style=for-the-badge" alt="UCI Online Retail II real data" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License" />
  <a href="https://colab.research.google.com/github/alirezz2030/rfm-customer-segmentation/blob/main/notebooks/01_rfm_segmentation.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" />
  </a>
</p>

**Data:** the **real UCI Online Retail II** dataset (Chen, 2012) — 1,067,371 invoice lines from a UK online gift retailer, 2009-12-01 to 2011-12-09 — rebuilt from the UCI workbook by [`src/download_data.py`](src/download_data.py). The synthetic file in `data/test_data/` is kept only as deterministic test data for the automated tests.

> **Outlier exclusion, in one sentence.** We exclude **25 extreme rows** that exceed the 3×IQR upper fences on **both** Quantity (>42) and UnitPrice (>£11.25); they carry **£78,437.91 (0.45% of gross sales value)**. The same outlier and return rules are used in the [companion cohort repository](https://github.com/alirezz2030/cohort-customer-analysis).

<p align="center">
  <img src="reports/figures/01_segment_value.png" width="900" alt="Net revenue by RFM segment: Champions and Loyal Customers earn most of the revenue" />
</p>
<p align="center">
  <img src="reports/figures/02_at_risk_opportunity.png" width="900" alt="Revenue held by Can't Lose Them and At Risk customers and illustrative win-back sizes" />
</p>
<p align="center">
  <img src="reports/figures/05_monthly_revenue.png" width="900" alt="Monthly net revenue and active customers across 25 calendar months" />
</p>

## Finding

**On the real 2009–2011 ledger, 2,388 Champions + Loyal Customers (40.9% of 5,836 scored customers) earn £13.79M — 84.4% of £16.35M scored net revenue.** The lapsed high-value pool of **851 Can't Lose Them + At Risk customers (14.6%) holds £1.60M (9.8%)**; a 20% win-back sizing scenario on that pool is worth about **£319,712** (arithmetic, not a forecast). Every pool customer has been inactive for more than 180 days (median recency 377 days), so this is the clearest retention target.

- **Scoring base:** 5,878 customers have at least one positive sale; 5,836 have positive net Monetary after returns and are scored. The other 42 (net −£72,404) are reported separately. Returns reduce gross sales of £17.30M by £1.08M (6.27%) to £16.21M net across all customers.
- **Robustness:** keeping the 25 extreme rows adds only £37,621 (top-2 share 84.43% vs 84.35%; 100% of customers keep their segment). Ignoring returns changes 2.0% of segments. Shifting every quintile cut-off by ±0.03 keeps 89.4–90.6% of customers in the same segment.
- **Returns are not a core problem:** aggregate returns are 3.53% of gross sales for Champions + Loyal Customers versus 4.00% for Hibernating + Need Attention. At customer level, 66% of high-value customers have at least one return versus 18% of low-value customers simply because they buy more often.
- **Seasonality is real:** monthly net revenue averages £648K (CV 32.7%) with a November peak; the UK is 82.7% of revenue. Category shares and the full tables are in [`docs/METHODS.md`](docs/METHODS.md).

## Recommendation

**Start with a randomised holdout win-back test on the at-risk pool, not a blanket discount.** The planning actions below cost £33,330 for all 851 pool customers (£39.17 each); split 426 treated / 425 holdout (195/195 Can't Lose Them, 231/230 At Risk), budget £16,680 for the treated arm, and measure **12-week incremental net revenue** versus holdout. The pilot can detect a ~6.6 percentage-point lift in a 10% reactivation baseline (80% power); a 5-point lift would need ~686 per arm, so the pool is a guardrail against blind rollout, not proof of a small effect.

**Recommendations table — the data has no margin.** All value figures below are **net revenue, not gross profit**. The dataset has no COGS, margin or campaign history; campaign costs and response rates are planning assumptions. Break-even response = cost per customer ÷ (assumed contribution margin × average trailing net revenue per customer); 100% margin is the optimistic lower bound because no margin data exists.

| Priority | Segment (customers) | Action | Cost / customer | Planning response | Break-even response (100% margin / 30% margin) |
|---:|---|---|---:|---:|---:|
| 1 | Can't Lose Them (390) | Personal win-back: call/email + £40 credit | £50 | 15% incremental win-back | **1.62%** / 5.39% |
| 1 | At Risk (461) | Automated win-back + £25 credit | £30 | 10% incremental win-back | **3.52%** / 11.72% |
| **1** | **Pool combined (851)** | **Win-back campaign** | **£39.17 avg** | **15% / 10%** | **2.09% / 6.95%** |
| 2 | Champions (1,255) | Loyalty perks, early access, referral asks; no blanket discount | £10 | 5% incremental revenue lift | — |
| 3 | Loyal Customers (1,133) | Loyalty tier + relevant upsell | £15 | 4% incremental revenue lift | — |
| 4 | Promising (263) + New Customers (353) | Guided second-order nudge; welcome series | £10–£15 | 15–20% second-order response | — |
| 5 | Need Attention (633) | Service/returns audit before any paid offer | £0 | No paid offer until returns understood | — |
| 6 | Hibernating (1,348) | Low-cost email reactivation only | £5 | 3% reactivation | — |

The planning response rates are well above break-even at 100% margin, but a responding customer need not return a full trailing revenue and margin is unknown — run the holdout and replace these assumptions with your own unit economics. Full priority reasoning, formulas and sensitivity tables are in [`docs/METHODS.md`](docs/METHODS.md) and the [executed notebook](notebooks/01_rfm_segmentation.ipynb).

## How to run

```bash
pip install -r requirements.txt

# 1. Rebuild the raw real file from UCI (optional: data/raw/online_retail_ii.csv.gz is committed)
python src/download_data.py

# 2. Run the tests (synthetic exact-answer tests + real-data regression tests)
python -m pytest -q

# 3. Execute the notebook end-to-end and regenerate reports/ and figures/
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_rfm_segmentation.ipynb
```

The notebook clones and runs in Colab via the badge above. Outputs regenerate under `reports/` and `reports/figures/`. The large intermediate `data/processed/online_retail_ii_cleaned.csv` is generated locally and gitignored; the smaller final segment table `data/processed/rfm_customer_segments.csv` is committed for convenience and regenerated by the notebook.

## Links and data source

- **Methods, data dictionary, full tables:** [`docs/METHODS.md`](docs/METHODS.md)
- **Companion cohort analysis (same outlier and return rules):** [alirezz2030/cohort-customer-analysis](https://github.com/alirezz2030/cohort-customer-analysis)
- **Citation:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5CG6D>. Licence: CC BY 4.0.
- **Code licence:** MIT — see [`LICENSE`](LICENSE).

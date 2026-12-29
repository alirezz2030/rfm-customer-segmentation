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

**Data:** the **real UCI Online Retail II** dataset (Chen, 2012) — 1,067,371 invoice lines from a UK online gift retailer, 2009-12-01 to 2011-12-09 — rebuilt from the UCI workbook by [`src/download_data.py`](src/download_data.py). The synthetic file in `data/test_data/` is kept only for deterministic tests.

> **Cleaning in one sentence.** We remove **3,746 explicit non-product adjustment/service/test lines** (net −£67,363.00; [audit](reports/non_product_exclusions.csv)) and then **25 extreme product rows** above both 3×IQR upper fences (**£78,437.91, 0.46% of gross product sales**); returns are kept and netted. These non-product, outlier and return rules are shared with the [companion cohort repository](https://github.com/alirezz2030/cohort-customer-analysis), so both analyses use the same 5,875-customer cleaned product base.

<p align="center">
  <img src="reports/figures/01_segment_value.png" width="900" alt="Net revenue by RFM segment: Champions and Loyal Customers earn most of the revenue" />
</p>
<p align="center">
  <img src="reports/figures/08_customer_concentration.png" width="900" alt="Lorenz curve of customer revenue and segment revenue shares after trimming the largest customers" />
</p>
<p align="center">
  <img src="reports/figures/02_at_risk_opportunity.png" width="900" alt="Revenue held by Can't Lose Them and At Risk customers and one-order incremental win-back scenarios" />
</p>
<p align="center">
  <img src="reports/figures/05_monthly_revenue.png" width="900" alt="Monthly net revenue and active customers across 25 calendar months" />
</p>

## Finding

**On the real 2009–2011 ledger, product lines only, 2,377 Champions + Loyal Customers (40.8% of 5,831 scored customers) earn £13.66M — 83.9% of £16.28M scored net revenue.** The lapsed high-value pool of **855 Can't Lose Them + At Risk customers (14.7%) holds £1.64M (10.1%)**; all 855 have been inactive for more than 180 days (median recency 378 days).

- **Scoring base:** 5,852 customers have a positive product sale; 5,831 have positive net Monetary after returns and are scored. The other 21 (net −£4,046) are reported separately. Returns reduce gross product sales of £16.99M by £0.71M (4.18%) to £16.28M net.
- **Concentration and returns:** revenue is whale-dependent but the at-risk pool is broad-based — trimming the top 10% of customers leaves **£1.14M across 820 pool customers**. Aggregate returns are modest for the high-value core (2.49% vs 14.42% for Hibernating + Need Attention, where a few large cancellations dominate). Seasonality is real (monthly net revenue averages £651K, CV 32.2%, November 2010 peak). Full tables and robustness checks are in [`docs/METHODS.md`](docs/METHODS.md).

## Recommendation

**Test the Can't Lose Them arm first; At Risk would need a 103% margin.** At the planning assumptions, Can't Lose Them breaks even at 10.09% incremental response with a 100% margin and needs a 67.3% margin at its 15% planning response. At Risk breaks even at 10.33% even with a 100% margin — above its 10% planning response — so it needs a 103.3% margin and should not get a funded paid win-back on these assumptions. Do not use a blanket discount.

**Pilot:** randomise **197 treated / 197 holdout** Can't Lose Them customers, budget **£9,850** for treatment (197 × £50), and measure **12-week incremental net revenue** versus holdout. With 197 per arm the pilot can detect roughly a 10-point lift in a 10% reactivation baseline (80% power); a 5-point lift would need ~686 per arm. The full-pool option and power details are in [`docs/METHODS.md`](docs/METHODS.md).

**The data has no margin or COGS.** All values are **net revenue, not gross profit**; campaign costs and responses are planning assumptions. Break-even incremental response = cost per treated customer ÷ (assumed contribution margin × average net order value), assuming one extra order per responder. Planning responses are **incremental lift over holdout**.

| Priority | Segment (customers) | Action | Cost / customer | Planning incremental response | Avg net order value | Break-even response (100% / 30% margin) | Margin needed at planned response |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | Can't Lose Them (394) | Personal win-back: call/email + £40 credit | £50 | 15% | £495.45 | **10.09%** / 33.64% | 67.3% |
| 1 | At Risk (461) | Automated win-back + £25 credit | £30 | 10% | £290.29 | **10.33%** / 34.45% | 103.3% |
| **1** | **Pool combined (855)** | **Win-back campaign** | **£39.22 avg** | **15% / 10%** | **£424.22** | **9.24% / 30.81%** | **78.6%** |
| 2 | Champions (1,247) | Loyalty perks, early access, referral asks; no blanket discount | £10 | 5% revenue lift | £517.80 | — | — |
| 3 | Loyal Customers (1,130) | Loyalty tier + relevant upsell | £15 | 4% revenue lift | £360.35 | — | — |
| 4 | Promising (267) | Guided second-order recommendation | £10 | 15% | £662.55 | 1.51% / 5.03% | 10.1% |
| 4 | New Customers (359) | Welcome series + £10 credit | £15 | 20% | £206.60 | 7.26% / 24.20% | 36.3% |
| 5 | Need Attention (632) | Service/returns audit before any paid offer | £0 | No paid offer | £139.74 | — | — |
| 6 | Hibernating (1,341) | Low-cost email reactivation only | £5 | 3% | £204.51 | 2.44% / 8.15% | 81.5% |

The combined pool would need a 78.6% margin at planning responses; at 30% it loses £20,731. Break-even grid, order-value ±25% sensitivity, holdout design and robustness checks are in [`docs/METHODS.md`](docs/METHODS.md).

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

The notebook runs in Colab via the badge above. Outputs regenerate under `reports/` and `reports/figures/`, including `non_product_exclusions.csv`, `customer_concentration.csv`, `segment_concentration.csv`, `concentration_sensitivity.csv`, `segment_order_values.csv` and `breakeven_sensitivity.csv`. The large intermediate `data/processed/online_retail_ii_cleaned.csv` is local and gitignored; `data/processed/rfm_customer_segments.csv` is committed for convenience and regenerated by the notebook.

## Links and data source

- **Methods, data dictionary, full tables and robustness checks:** [`docs/METHODS.md`](docs/METHODS.md)
- **Companion cohort analysis (same non-product, outlier and return rules):** [alirezz2030/cohort-customer-analysis](https://github.com/alirezz2030/cohort-customer-analysis)
- **Citation:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5CG6D>. Licence: CC BY 4.0.
- **Code licence:** MIT — see [`LICENSE`](LICENSE).

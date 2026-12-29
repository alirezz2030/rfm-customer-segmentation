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

> **Non-product lines removed first.** We exclude **3,746 non-product adjustment/service/test lines** (14 codes; gross £307,526.55, returns −£374,889.55, net −£67,363.00) before the outlier audit so postage (`POST`, `DOT`), carriage (`C2`, `23444`), manual adjustments (`M`), discounts (`D`), charges (`23574`), bank charges, sample pads, commission, adjustments and test entries cannot inflate product revenue, Frequency, Monetary or segment membership. Non-standard codes that are real products (for example `SP1002`, KID'S CHALKBOARD/EASEL) are kept. Full table: [`reports/non_product_exclusions.csv`](reports/non_product_exclusions.csv).
>
> **Outlier exclusion, in one sentence.** On the remaining product lines we exclude **25 extreme rows** that exceed the 3×IQR upper fences on **both** Quantity (>42) and UnitPrice (>£11.25); they carry **£78,437.91 (0.46% of gross product sales value)**. The non-product exclusion, outlier rule and return rule are shared with the [companion cohort repository](https://github.com/alirezz2030/cohort-customer-analysis), so both product analyses use the same 5,875-customer cleaned product base.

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

**On the real 2009–2011 ledger, product lines only, 2,377 Champions + Loyal Customers (40.8% of 5,831 scored customers) earn £13.66M — 83.9% of £16.28M scored net revenue.** The lapsed high-value pool of **855 Can't Lose Them + At Risk customers (14.7%) holds £1.64M (10.1%)**; a 20% incremental-response sizing scenario (20% of the pool placing one order at the £424.22 average net order value) is worth about **£72,542** in net revenue (arithmetic, not a forecast). All 855 pool customers have been inactive for more than 180 days (median recency 378 days), making this the clearest retention target.

- **Scoring base:** 5,852 customers have at least one positive product sale; 5,831 have positive net Monetary after returns and are scored. The other 21 (net −£4,046) are reported separately. Returns reduce gross product sales of £16.99M by £0.71M (4.18%) to £16.28M net (£16,278,916.38 across the cleaned file; scored customers account for £16,284,368.13).
- **Whale dependence is material but does not erase the pool:** the top 1% / 5% / 10% of scored customers earn **31.1% / 51.0% / 63.1%** of scored revenue (Gini 0.735, HHI 42.7; 275 customers — 4.72% — produce half the revenue). After trimming the top 10% (584 customers, 63.1% of revenue), the Champions + Loyal share falls from 83.9% to **65.3%** while the at-risk pool rises from 10.1% to **19.0%** and still holds **£1.14M** across 820 customers. Champions are concentrated (top 10% = 55.2% of Champion revenue, Gini 0.622); At Risk is broad-based (top 10% = 13.8%, Gini 0.116).
- **Robustness:** including the 3,746 non-product lines (old base) changes segment membership for 1.3% of customers and lifts top-2 share to 84.4%. Keeping the 25 extreme product rows adds £75,942 (top-2 share 84.0% vs 83.9%; 99.9% keep their segment). Ignoring returns changes 1.4% of segments; shifting every quintile cut-off by ±0.03 keeps 89.3–90.9% of customers in the same segment.
- **Returns are not a core problem, but netting creates outliers:** aggregate returns are 2.49% of gross sales for Champions + Loyal Customers versus 14.42% for Hibernating + Need Attention, the latter driven by a few very large near-cancelled orders. At customer level, 64.8% of high-value customers have at least one return versus 17.0% of low-value customers, largely because they buy more often; mean customer return rates are 1.93% vs 2.27%.
- **Seasonality is real:** monthly net revenue averages £651K (CV 32.2%) with a November 2010 peak; the UK is 83.5% of revenue. Category shares and the full tables are in [`docs/METHODS.md`](docs/METHODS.md).

## Recommendation

**Start with a randomised holdout win-back test on the at-risk pool, not a blanket discount.** The planning actions cost £33,530 for all 855 pool customers (£39.22 average); split 428 treated / 427 holdout (197/197 Can't Lose Them, 231/230 At Risk), budget £16,780 for the treated arm, and measure **12-week incremental net revenue** versus holdout. The pilot can detect a ~6.6 percentage-point lift in a 10% reactivation baseline (80% power); a 5-point lift would need ~686 per arm, so the pool is a guardrail against blind rollout, not proof of a small effect.

**Recommendations table — the data has no margin.** All value figures are **net revenue, not gross profit**. The dataset has no COGS, margin or campaign history; campaign costs and response rates are planning assumptions. For response campaigns, **break-even incremental response = cost per treated customer ÷ (assumed contribution margin × average net order value)**, where average net order value is segment net revenue ÷ its positive invoices. It assumes one extra order per responder, not a returning customer's entire trailing spend. Planning responses are **incremental lift over holdout**.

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

For the combined pool row, break-even response assumes a uniform response across the pool at the average cost (£39.22) and average order value (£424.22); the margin needed at planned response uses the actual 15% / 10% mix. Break-even figures in the other rows apply only to one-order response campaigns; Champions and Loyal Customers are revenue-lift priorities, not single-response campaigns.

The 15% / 10% planning responses generate £29,281 + £13,382 = **£42,663** of planning incremental net revenue. At a 30% margin that is only **£12,799** of contribution against **£33,530** of campaign cost — a net **−£20,731** — so the plan does **not** pay back at 30% margin and needs about a **78.6%** contribution margin to break even. With order value 25% lower, the pool's break-even response rises to 12.33% (100% margin) / 41.09% (30% margin); with order value 25% higher it falls to 7.40% / 24.65%. These are tests to run with your own unit economics, not forecasts.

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

The notebook clones and runs in Colab via the badge above. Outputs regenerate under `reports/` and `reports/figures/`, including `non_product_exclusions.csv`, `customer_concentration.csv`, `segment_concentration.csv`, `concentration_sensitivity.csv`, `segment_order_values.csv` and `breakeven_sensitivity.csv`. The large intermediate `data/processed/online_retail_ii_cleaned.csv` is generated locally and gitignored; the smaller final segment table `data/processed/rfm_customer_segments.csv` is committed for convenience and regenerated by the notebook.

## Links and data source

- **Methods, data dictionary, full tables:** [`docs/METHODS.md`](docs/METHODS.md)
- **Companion cohort analysis (same non-product, outlier and return rules):** [alirezz2030/cohort-customer-analysis](https://github.com/alirezz2030/cohort-customer-analysis)
- **Citation:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5CG6D>. Licence: CC BY 4.0.
- **Code licence:** MIT — see [`LICENSE`](LICENSE).

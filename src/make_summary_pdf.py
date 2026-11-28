"""Build the 2-page PDF project summary in docs/project_summary.pdf.

Uses only matplotlib (PdfPages) so the repo needs no extra PDF library.
Numbers are read from the project's own Gold outputs, DQ reports and model
metrics at build time.

    python -m src.make_summary_pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

matplotlib.use("Agg")

BASE = Path(__file__).resolve().parent.parent
LAKE = BASE / "data" / "lakehouse"
DOCS = BASE / "docs"


def _para(fig, x, y, text, size=10, weight="normal", color="#222222"):
    fig.text(x, y, text, fontsize=size, fontweight=weight, color=color,
             ha="left", va="top", wrap=True)


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    silver_total = sum(
        len(pd.read_csv(f)) for f in (LAKE / "silver").glob("service_date=*/part-0000.csv"))
    monthly = pd.read_csv(LAKE / "gold" / "monthly_cost_by_category.csv")
    denial = pd.read_csv(LAKE / "gold" / "denial_rate_by_provider_type.csv")
    feats = pd.read_csv(LAKE / "gold" / "ml_features.csv")
    dim_m = pd.read_csv(LAKE / "dim" / "members_scd2.csv")
    dim_p = pd.read_csv(LAKE / "dim" / "providers_scd2.csv")
    metrics = json.loads((DOCS / "model_metrics.json").read_text())
    quarantined = sum(len(pd.read_csv(f)) for f in (LAKE / "quarantine").glob("*.csv"))

    total_billed = float(monthly["billed_amount"].sum())
    total_paid = float(monthly["paid_amount"].sum())
    total_claims = int(monthly["claims"].sum())
    denial_rate = float(monthly["denied_claims"].sum() / total_claims)
    n_days = len(list((LAKE / "silver").glob("service_date=*")))
    cat_totals = (monthly.groupby("service_category")["paid_amount"].sum()
                  .sort_values(ascending=False))

    out = DOCS / "project_summary.pdf"
    with PdfPages(out) as pdf:
        # ---- Page 1: overview + architecture -------------------------
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.07, 0.95, "Healthcare Claims Lakehouse", fontsize=18,
                 fontweight="bold", color="#1f4e79")
        fig.text(0.07, 0.92, "Daily Build Series — Day 3  •  Personal portfolio project (synthetic data)",
                 fontsize=10, color="#555555")
        _para(fig, 0.07, 0.88,
              "Problem: a health plan adjudicates thousands of claims a day and "
              "needs to know what it spends, where denials concentrate, and which "
              "claims are likely to be denied before a reviewer touches them — "
              "from claim feeds that arrive late, duplicated, and sometimes "
              "wrong. This project builds that picture as a medallion lakehouse: "
              "Bronze raw claims, Silver cleaned claims partitioned by service "
              "date, Gold cost and denial tables, and a trained denial-prediction "
              "model on leakage-safe ML features. Everything runs twice: once as "
              "PySpark + Delta Lake, once as a pandas twin on a laptop with no "
              "JVM.", size=10)
        _para(fig, 0.07, 0.76, "Stack", size=12, weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.73,
              "PySpark + Delta Lake (production twin)  •  pandas (local twin)  •  "
              "Airflow DAG  •  Snowflake SQL (DDL, MERGE, feature view)  •  "
              "numpy logistic regression  •  Python synthetic generator  •  "
              "unittest (stdlib only)", size=10)
        _para(fig, 0.07, 0.68, "Architecture", size=12, weight="bold", color="#1f4e79")
        img = plt.imread(DOCS / "architecture.png")
        ax = fig.add_axes([0.07, 0.38, 0.86, 0.28])
        ax.imshow(img)
        ax.axis("off")
        _para(fig, 0.07, 0.35, "Engineering highlights (new in Day 3)", size=12,
              weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.32,
              "• THREE loads, not two — full + two incremental loads, each advancing "
              "the watermark and evolving both SCD Type 2 dimensions.\n"
              "• A TRAINED model, not just features — logistic regression on "
              "leakage-safe history features, validated on a time-based split, "
              f"ROC-AUC {metrics['roc_auc']:.3f}.\n"
              "• Leakage-safe history features — member/provider denial history "
              "computed only from earlier claims (window functions).\n"
              "• A DQ report per load — 13 checks with a pass-rate chart, so the "
              "gate's evidence is visible, not just a green light.\n"
              "• Late-arrival tolerance of 72 hours — late claims inside the window "
              "are accepted; older rows are quarantined with a reason.", size=10)
        _para(fig, 0.07, 0.10, "Honest framing", size=12, weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.07,
              "Personal portfolio project built on fully synthetic data. MapleCare "
              "Health Plan is a fictional payer. Nothing here is employer, client, "
              "or production work; the streaming source is a local simulation, "
              "labelled as such in the code.", size=10)
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 2: results ------------------------------------------
        fig = plt.figure(figsize=(8.5, 11))
        fig.text(0.07, 0.95, "Results — 30 days of synthetic claims (Nov 2026)",
                 fontsize=15, fontweight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.91,
              f"• Silver claims: {silver_total:,} across {n_days} service-date partitions\n"
              f"• Total billed: ${total_billed:,.0f}  •  Total paid: ${total_paid:,.0f} "
              f"({total_paid / total_billed:.0%} of billed)\n"
              f"• Overall denial rate: {denial_rate:.1%} across {total_claims:,} claims\n"
              f"• ML feature rows: {len(feats):,}  •  Model ROC-AUC: {metrics['roc_auc']:.3f} "
              f"(precision {metrics['precision']:.2f}, recall {metrics['recall']:.2f})\n"
              f"• SCD2 dimensions: {len(dim_m)} member rows, {len(dim_p)} provider rows\n"
              f"• Quarantined rows: {quarantined} (duplicates, late, invalid — parked, not dropped)\n"
              f"• Tests: see tests/ (run: python -m unittest discover -s tests -v)", size=10)
        _para(fig, 0.07, 0.74, "Paid amount by service category", size=12,
              weight="bold", color="#1f4e79")
        table_text = "\n".join(
            f"{cat:<22} ${amt:>12,.0f}" for cat, amt in cat_totals.items())
        fig.text(0.07, 0.71, table_text, fontsize=11, family="monospace", va="top")
        ax1 = fig.add_axes([0.07, 0.47, 0.86, 0.20])
        ax1.imshow(plt.imread(DOCS / "chart_denial_by_provider_type.png"))
        ax1.axis("off")
        ax2 = fig.add_axes([0.07, 0.24, 0.86, 0.20])
        ax2.imshow(plt.imread(DOCS / "chart_dq_report.png"))
        ax2.axis("off")
        _para(fig, 0.07, 0.20, "How to run", size=12, weight="bold", color="#1f4e79")
        _para(fig, 0.07, 0.17,
              "python -m src.run_local_demo     # 3 loads: full + 2 incremental, Gold, features\n"
              "python -m src.train_model        # denial model + model card\n"
              "python -m unittest discover -s tests -v\n"
              "python -m src.streaming_sim --input data/raw/claims.csv\n"
              "python -m src.make_visuals && python -m src.make_summary_pdf", size=10)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

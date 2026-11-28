"""Generate the visuals committed under docs/.

Charts are built from the project's own Gold/output data (never invented
numbers): paid cost by category, denial rate by provider type, the monthly
cost trend, and the DQ pass-rate chart from the per-load DQ reports. The
architecture diagram is drawn with matplotlib patches.

    python -m src.make_visuals
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use("Agg")

BASE = Path(__file__).resolve().parent.parent
LAKE = BASE / "data" / "lakehouse"
DOCS = BASE / "docs"

plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
BLUE = "#1f4e79"
MIDBLUE = "#2e75b6"
LIGHTBLUE = "#5b9bd5"
ORANGE = "#e67e22"
GREEN = "#70ad47"
RED = "#c00000"


def cost_by_category() -> Path:
    monthly = pd.read_csv(LAKE / "gold" / "monthly_cost_by_category.csv")
    totals = (monthly.groupby("service_category")["paid_amount"].sum()
              .sort_values())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [ORANGE if c == "Hospital Inpatient" else BLUE
              for c in totals.index]
    ax.barh(totals.index, totals.values / 1000, color=colors)
    for i, v in enumerate(totals.values / 1000):
        ax.text(v + 1, i, f"${v:,.0f}k", va="center")
    ax.set_xlabel("Paid amount, Nov 2026 ($ thousands)")
    ax.set_title("Paid claims cost by service category — inpatient dominates")
    ax.set_xlim(0, totals.max() / 1000 * 1.18)
    fig.tight_layout()
    out = DOCS / "chart_cost_by_category.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def denial_by_provider_type() -> Path:
    denial = pd.read_csv(LAKE / "gold" / "denial_rate_by_provider_type.csv")
    denial = denial.sort_values("denial_rate")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [RED if r > 0.15 else ORANGE if r > 0.10 else GREEN
              for r in denial["denial_rate"]]
    ax.barh(denial["provider_type"], denial["denial_rate"] * 100, color=colors)
    for i, (r, n) in enumerate(zip(denial["denial_rate"], denial["claims"])):
        ax.text(r * 100 + 0.3, i, f"{r:.1%}  (n={n:,})", va="center")
    ax.set_xlabel("Denial rate (%)")
    ax.set_title("Denial rate by provider type — Dental and Pharmacy denied most")
    ax.set_xlim(0, denial["denial_rate"].max() * 100 * 1.45)
    fig.tight_layout()
    out = DOCS / "chart_denial_by_provider_type.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def weekly_trend() -> Path:
    """Weekly trend — one service month of data is a single point, so the
    trend is drawn by ISO week instead (5 weeks in the 30-day window)."""
    parts = [pd.read_csv(f) for f in sorted(
        (LAKE / "silver").glob("service_date=*/part-0000.csv"))]
    silver = pd.concat(parts, ignore_index=True)
    silver["service_date"] = pd.to_datetime(silver["service_date"])
    silver["week"] = silver["service_date"].dt.strftime("%Y-W%V")
    trend = (silver.groupby("week")
             .agg(paid=("paid_amount", "sum"), billed=("billed_amount", "sum"),
                  claims=("claim_id", "count"), denied=("denied_flag", "sum"))
             .reset_index())
    trend["denial_rate"] = trend["denied"] / trend["claims"]
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(trend["week"], trend["paid"] / 1000, marker="o",
             linewidth=2, color=BLUE, label="Paid ($k)")
    ax1.plot(trend["week"], trend["billed"] / 1000, marker="s",
             linewidth=1.5, color=LIGHTBLUE, label="Billed ($k)")
    ax1.set_ylabel("Amount ($ thousands)")
    ax1.set_xlabel("ISO week")
    ax2 = ax1.twinx()
    ax2.plot(trend["week"], trend["denial_rate"] * 100, marker="^",
             linewidth=2, color=ORANGE, label="Denial rate (%)")
    ax2.set_ylabel("Denial rate (%)")
    ax1.set_title("Weekly trend — paid vs billed, with denial rate (Nov 2026)")
    ax1.legend(loc="upper left")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    out = DOCS / "chart_weekly_trend.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def dq_report_chart() -> Path:
    reports = sorted((LAKE / "_state").glob("dq_report_*.json"))
    rows = []
    for report_file in reports:
        for entry in json.loads(report_file.read_text()):
            rows.append({
                "load": report_file.stem.replace("dq_report_", ""),
                "check": entry["check"],
                "passed": entry["passed"],
                "critical": entry["critical"],
            })
    dq = pd.DataFrame(rows)
    summary = (dq.groupby("load")["passed"]
               .agg(["sum", "count"]).reset_index())
    summary["pass_rate"] = summary["sum"] / summary["count"] * 100
    fig, ax = plt.subplots(figsize=(9, 4.2))
    colors = [GREEN if r == 100 else ORANGE for r in summary["pass_rate"]]
    ax.bar(summary["load"], summary["pass_rate"], color=colors)
    for i, r in enumerate(summary["pass_rate"]):
        ax.text(i, r + 1.5, f"{r:.0f}%", ha="center")
    ax.set_ylim(0, 115)
    ax.set_ylabel("DQ checks passed (%)")
    ax.set_title("Data-quality gate — every critical check passed on every load")
    fig.tight_layout()
    out = DOCS / "chart_dq_report.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def architecture() -> Path:
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, body, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                                    fc=color, ec="white", lw=1.5))
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="top",
                color="white", fontsize=11, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.85, body, ha="center", va="top",
                color="white", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=14, color="#333333", lw=1.5))

    box(0.3, 4.3, 2.4, 1.3, "Generator", "Synthetic claims\n1,500 members x 120 providers", LIGHTBLUE)
    box(3.2, 4.3, 2.4, 1.3, "Bronze", "Raw claims + lines\n+ duplicates/dirty rows", "#808080")
    box(6.1, 4.3, 2.4, 1.3, "Silver (partitioned)", "Cleaned + deduped\nby service_date", MIDBLUE)
    box(9.0, 4.3, 1.7, 1.3, "DQ Gate", "13 checks\nfail = stop", RED)
    box(3.2, 2.4, 2.4, 1.3, "SCD2 Dims", "Members + providers\nplan / fee-schedule history", GREEN)
    box(6.1, 2.4, 2.4, 1.3, "Gold", "Monthly cost /\ndenial / PMPM", BLUE)
    box(9.0, 2.4, 1.7, 1.3, "ML Model", "Denial prediction\nlogistic + AUC", "#7030a0")
    box(0.3, 2.4, 2.4, 1.3, "Streaming sim", "Micro-batches\n(batch-*.csv)", LIGHTBLUE)
    box(0.3, 0.5, 2.4, 1.3, "Quarantine", "Late > 72h, dupes,\ninvalid — parked", ORANGE)
    box(3.2, 0.5, 5.4, 1.3, "Airflow DAG — healthcare_claims_lakehouse (daily 06:00)",
         "land >> bronze >> silver >> scd2\n>> quality_gate >> gold >> ml_features >> train_model >> publish",
         "#404040")
    box(9.0, 0.5, 1.7, 1.3, "Snowflake SQL", "DDL + MERGE\n+ feature view", MIDBLUE)

    arrow(2.7, 4.95, 3.2, 4.95)
    arrow(5.6, 4.95, 6.1, 4.95)
    arrow(8.5, 4.95, 9.0, 4.95)
    arrow(2.7, 3.05, 3.2, 3.05)
    arrow(5.6, 3.05, 6.1, 3.05)
    arrow(8.5, 3.05, 9.0, 3.05)
    arrow(7.3, 4.3, 7.3, 3.7)
    arrow(4.4, 4.3, 4.4, 3.7)
    arrow(8.5, 4.3, 8.5, 3.7)
    ax.text(5.5, 5.85, "Healthcare Claims Lakehouse — medallion architecture",
            ha="center", fontsize=13, fontweight="bold", color=BLUE)
    fig.tight_layout()
    out = DOCS / "architecture.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    for fn in (cost_by_category, denial_by_provider_type, weekly_trend,
               dq_report_chart, architecture):
        print(f"Wrote {fn()}")


if __name__ == "__main__":
    main()

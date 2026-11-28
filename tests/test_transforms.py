"""Tests for src.transforms — run with: python -m unittest discover -s tests -v

Standard library only. Fixtures are tiny hand-built claim frames so every
rule is pinned by an explicit example.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.transforms import (add_history_features, apply_scd2,
                            assert_quality, build_ml_features, clean_silver,
                            dq_report, gold_denial_rate_by_provider_type,
                            gold_member_cost_summary,
                            gold_monthly_cost_by_category,
                            gold_provider_performance, load_incremental,
                            read_watermark, write_partitioned,
                            write_watermark)


def _claims() -> pd.DataFrame:
    return pd.DataFrame([
        {"claim_id": "CLM-000001", "member_id": "MBR-00001",
         "provider_id": "PRV-0001", "service_date": "2026-11-01",
         "submitted_date": "2026-11-03", "days_to_submit": 2,
         "service_category": "Physician Services", "units": 1,
         "billed_amount": 180.0, "allowed_amount": 150.0, "paid_amount": 140.0,
         "status": "PAID", "denial_reason": None},
        {"claim_id": "CLM-000002", "member_id": "MBR-00001",
         "provider_id": "PRV-0002", "service_date": "2026-11-02",
         "submitted_date": "2026-11-05", "days_to_submit": 3,
         "service_category": "Dental", "units": 2,
         "billed_amount": 420.0, "allowed_amount": 300.0, "paid_amount": 0.0,
         "status": "DENIED", "denial_reason": "Coding error"},
        {"claim_id": "CLM-000003", "member_id": "MBR-00002",
         "provider_id": "PRV-0001", "service_date": "2026-11-02",
         "submitted_date": "2026-11-04", "days_to_submit": 2,
         "service_category": "Pharmacy", "units": 1,
         "billed_amount": 90.0, "allowed_amount": 80.0, "paid_amount": 0.0,
         "status": "PENDING", "denial_reason": None},
    ])


def _dims() -> tuple[pd.DataFrame, pd.DataFrame]:
    members = pd.DataFrame([
        {"member_id": "MBR-00001", "age_band": "35-49", "sex": "F",
         "region": "Toronto", "plan_type": "Standard",
         "valid_from": "2026-11-01", "valid_to": None, "is_current": 1},
        {"member_id": "MBR-00002", "age_band": "50-64", "sex": "M",
         "region": "Ottawa", "plan_type": "Plus",
         "valid_from": "2026-11-01", "valid_to": None, "is_current": 1},
    ])
    providers = pd.DataFrame([
        {"provider_id": "PRV-0001", "provider_type": "Physician",
         "specialty": "Physician care", "region": "Toronto",
         "fee_schedule_version": "2026-A",
         "valid_from": "2026-11-01", "valid_to": None, "is_current": 1},
        {"provider_id": "PRV-0002", "provider_type": "Dental",
         "specialty": "Dental care", "region": "Toronto",
         "fee_schedule_version": "2026-A",
         "valid_from": "2026-11-01", "valid_to": None, "is_current": 1},
    ])
    return members, providers


class TestWatermark(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            self.assertIsNone(read_watermark(state))
            write_watermark(state, datetime(2026, 11, 5, 10, 0))
            self.assertEqual(read_watermark(state),
                             pd.Timestamp("2026-11-05 10:00:00"))
            self.assertTrue((state / "watermark.json").exists())

    def test_partitioned_manifest(self):
        silver = clean_silver(_claims())
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_partitioned(silver, Path(tmp))
            self.assertEqual(set(manifest), {"2026-11-01", "2026-11-02"})
            self.assertEqual(manifest["2026-11-02"], 2)
            self.assertTrue((Path(tmp) / "service_date=2026-11-01"
                             / "part-0000.csv").exists())


class TestIncrementalLoad(unittest.TestCase):
    def test_all_accepted_on_first_load(self):
        accepted, quarantined = load_incremental(_claims(), None, set())
        self.assertEqual(len(accepted), 3)
        self.assertEqual(len(quarantined), 0)

    def test_duplicate_quarantined(self):
        accepted, quarantined = load_incremental(
            _claims(), None, {"CLM-000001"})
        self.assertEqual(len(accepted), 2)
        self.assertEqual(quarantined.iloc[0]["quarantine_reason"], "duplicate")

    def test_late_within_tolerance_accepted(self):
        late = _claims().head(1).copy()
        late["service_date"] = "2026-11-04"
        late["submitted_date"] = "2026-11-05"
        accepted, quarantined = load_incremental(
            late, pd.Timestamp("2026-11-06"), set())
        self.assertEqual(len(accepted), 1)  # 48h late < 72h tolerance
        self.assertEqual(len(quarantined), 0)

    def test_too_late_quarantined(self):
        late = _claims().head(1).copy()
        late["service_date"] = "2026-11-01"
        late["submitted_date"] = "2026-11-02"
        accepted, quarantined = load_incremental(
            late, pd.Timestamp("2026-11-06"), set())
        self.assertEqual(len(accepted), 0)
        self.assertEqual(quarantined.iloc[0]["quarantine_reason"], "too_late")

    def test_invalid_amount_quarantined(self):
        bad = _claims().head(1).copy()
        bad["billed_amount"] = -5.0
        _, quarantined = load_incremental(bad, None, set())
        self.assertEqual(quarantined.iloc[0]["quarantine_reason"],
                         "invalid_amount")

    def test_invalid_dates_quarantined(self):
        bad = _claims().head(1).copy()
        bad["service_date"] = "2026-11-10"  # after submitted_date
        _, quarantined = load_incremental(bad, None, set())
        self.assertEqual(quarantined.iloc[0]["quarantine_reason"],
                         "invalid_dates")


class TestCleanSilver(unittest.TestCase):
    def test_derived_fields(self):
        silver = clean_silver(_claims())
        self.assertEqual(list(silver["denied_flag"]), [0, 1, 0])
        self.assertEqual(list(silver["member_cost_share"]), [10.0, 300.0, 80.0])
        self.assertEqual(list(silver["service_month"]), ["2026-11"] * 3)

    def test_dedupe_keeps_first(self):
        dupes = pd.concat([_claims(), _claims().head(1)], ignore_index=True)
        silver = clean_silver(dupes)
        self.assertEqual(len(silver), 3)
        self.assertEqual(silver["claim_id"].nunique(), 3)


class TestScd2(unittest.TestCase):
    def test_first_snapshot_creates_current_rows(self):
        members, _ = _dims()
        dim = apply_scd2(pd.DataFrame(), members, "2026-11-01",
                         key="member_id", tracked=["plan_type", "region"])
        self.assertEqual(len(dim), 2)
        self.assertTrue((dim["is_current"] == 1).all())

    def test_unchanged_snapshot_adds_nothing(self):
        members, _ = _dims()
        dim = apply_scd2(pd.DataFrame(), members, "2026-11-01",
                         key="member_id", tracked=["plan_type", "region"])
        dim2 = apply_scd2(dim, members, "2026-11-05",
                          key="member_id", tracked=["plan_type", "region"])
        self.assertEqual(len(dim2), 2)

    def test_plan_change_closes_and_opens(self):
        members, _ = _dims()
        dim = apply_scd2(pd.DataFrame(), members, "2026-11-01",
                         key="member_id", tracked=["plan_type", "region"])
        changed = members.copy()
        changed.loc[changed["member_id"] == "MBR-00001", "plan_type"] = "Premium"
        dim2 = apply_scd2(dim, changed, "2026-11-05",
                          key="member_id", tracked=["plan_type", "region"])
        self.assertEqual(len(dim2), 3)
        hist = dim2[(dim2["member_id"] == "MBR-00001")
                    & (dim2["is_current"] == 0)]
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist.iloc[0]["plan_type"], "Standard")
        self.assertEqual(hist.iloc[0]["valid_to"], "2026-11-04")
        current = dim2[(dim2["member_id"] == "MBR-00001")
                       & (dim2["is_current"] == 1)]
        self.assertEqual(current.iloc[0]["plan_type"], "Premium")

    def test_new_key_inserted(self):
        members, _ = _dims()
        dim = apply_scd2(pd.DataFrame(), members, "2026-11-01",
                         key="member_id", tracked=["plan_type", "region"])
        bigger = pd.concat([members, pd.DataFrame([{
            "member_id": "MBR-00003", "age_band": "18-34", "sex": "F",
            "region": "London", "plan_type": "Standard",
            "valid_from": "2026-11-05", "valid_to": None, "is_current": 1,
        }])], ignore_index=True)
        dim2 = apply_scd2(dim, bigger, "2026-11-05",
                          key="member_id", tracked=["plan_type", "region"])
        self.assertEqual(len(dim2), 3)


class TestDataQuality(unittest.TestCase):
    def test_clean_data_passes_gate(self):
        members, providers = _dims()
        silver = clean_silver(_claims())
        report = assert_quality(silver, members, providers)
        failed = [c["check"] for c in report
                  if c["critical"] and not c["passed"]]
        self.assertEqual(failed, [])
        # The warn-level pending-rate check may fail on a 3-row fixture;
        # it is reported, never a gate failure.

    def test_gate_fails_on_unknown_member(self):
        members, providers = _dims()
        silver = clean_silver(_claims())
        silver.loc[0, "member_id"] = "MBR-99999"
        report = dq_report(silver, members, providers)
        failed = [c["check"] for c in report if c["critical"] and not c["passed"]]
        self.assertIn("member_in_dimension", failed)
        with self.assertRaises(ValueError):
            assert_quality(silver, members, providers)

    def test_gate_fails_when_paid_exceeds_allowed(self):
        members, providers = _dims()
        silver = clean_silver(_claims())
        silver.loc[0, "paid_amount"] = 999.0
        report = dq_report(silver, members, providers)
        failed = [c["check"] for c in report if c["critical"] and not c["passed"]]
        self.assertIn("paid_le_allowed", failed)


class TestGold(unittest.TestCase):
    def test_monthly_cost_math(self):
        silver = clean_silver(_claims())
        gold = gold_monthly_cost_by_category(silver)
        self.assertEqual(len(gold), 3)  # 3 categories in Nov
        dental = gold[gold["service_category"] == "Dental"].iloc[0]
        self.assertEqual(dental["claims"], 1)
        self.assertEqual(dental["denial_rate"], 1.0)
        self.assertEqual(dental["billed_amount"], 420.0)

    def test_denial_rate_by_provider_type(self):
        _, providers = _dims()
        silver = clean_silver(_claims())
        gold = gold_denial_rate_by_provider_type(silver, providers)
        dental = gold[gold["provider_type"] == "Dental"].iloc[0]
        self.assertEqual(dental["denial_rate"], 1.0)
        physician = gold[gold["provider_type"] == "Physician"].iloc[0]
        self.assertEqual(physician["denial_rate"], 0.0)

    def test_member_cost_summary_pmpm(self):
        silver = clean_silver(_claims())
        gold = gold_member_cost_summary(silver, n_months=1)
        mbr1 = gold[gold["member_id"] == "MBR-00001"].iloc[0]
        self.assertEqual(mbr1["claims"], 2)
        self.assertEqual(mbr1["paid_amount"], 140.0)
        self.assertEqual(mbr1["pmpm_paid"], 140.0)

    def test_provider_performance(self):
        _, providers = _dims()
        silver = clean_silver(_claims())
        gold = gold_provider_performance(silver, providers)
        self.assertEqual(len(gold), 2)
        self.assertEqual(gold.iloc[0]["provider_id"], "PRV-0002")  # highest denial


class TestHistoryFeatures(unittest.TestCase):
    def test_first_claim_has_zero_history(self):
        silver = clean_silver(_claims())
        hist = add_history_features(silver)
        first = hist[hist["claim_id"] == "CLM-000001"].iloc[0]
        self.assertEqual(first["member_prior_claims"], 0)
        self.assertEqual(first["member_prior_denials"], 0)
        self.assertEqual(first["provider_prior_denial_rate"], 0.0)

    def test_second_claim_sees_first_denial(self):
        silver = clean_silver(_claims())
        hist = add_history_features(silver)
        second = hist[hist["claim_id"] == "CLM-000002"].iloc[0]
        self.assertEqual(second["member_prior_claims"], 1)
        self.assertEqual(second["member_prior_denials"], 0)  # first was PAID
        # Provider PRV-0002 has no earlier claim, so its rate is 0.
        self.assertEqual(second["provider_prior_denial_rate"], 0.0)

    def test_ml_features_shape_and_labels(self):
        silver = clean_silver(_claims())
        feats = build_ml_features(silver)
        self.assertEqual(len(feats), 3)
        self.assertIn("label_denied", feats.columns)
        self.assertEqual(list(feats["label_denied"]), [0, 1, 0])
        self.assertTrue(feats["is_dental"].sum(), 1)


if __name__ == "__main__":
    unittest.main()

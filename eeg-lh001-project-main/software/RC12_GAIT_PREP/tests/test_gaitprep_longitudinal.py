"""Synthetic calculations only; fixtures are not physiological evidence."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_gaitprep_longitudinal as longitudinal
import eeg_gaitprep_protocol as protocol


def _digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def record(day, purpose, seed=1):
    """Unit fixture with known independent day/role structure, not captured EEG."""
    rng = np.random.default_rng(seed)
    plan = protocol.make_plan(seed, "formal", purpose)
    rows = []
    for trial in plan:
        label = trial["label"]
        values = rng.normal(0, .7, 2) + (np.array([-3., -1.]) if label == "prepare_step" else 0)
        rows.append(dict(index=trial["index"], role=trial["role"], electrode="Cz",
            instruction_label=label, beta_db=float(values[0]), mu_db=float(values[1]),
            research_included=True, automatic_qc_pass=True, manual_review_pass=True,
            review=dict(decision="keep", task_compliance="yes", early_movement="not_observed",
                        eye_head_jaw_motion="not_observed", signal_issue="no_concern", reviewer="unit-test")))
    result = dict(version="1.1.0", source="REAL_EEG", mode="formal", purpose=purpose,
                  date=day, subject_id="TEST_ONLY", side="right", mapping_id="wide16_v1",
                  channels=protocol.MAPPINGS["wide16_v1"]["channels"],
                  reference={"reference_location": "左耳垂", "rld_location": "AFz", "rld_active": False},
                  analysis_config_sha256=_digest("analysis-config"), complete=True,
                  capture_issues=[], protocol_issues=[], trial_metrics=rows)
    return dict(result=result, raw_sha256=_digest("raw" + day), protocol_sha256=_digest("protocol" + day),
                analysis_folder="unit-fixture-not-real-data", manifest_sha256=_digest("manifest" + day))


def dataset():
    return [record("2026-11-01", "development", 1), record("2026-11-02", "development", 2),
            record("2026-11-03", "validation", 3)]


class LongitudinalTests(unittest.TestCase):
    def test_two_days_train_one_later_date_is_explicitly_preliminary(self):
        output = longitudinal.evaluate_records(dataset())
        self.assertEqual(output["status"], "evaluated_preliminary")
        self.assertEqual(output["evaluated_validation_dates"], 1)
        self.assertEqual(len(output["predictions"]), 24)
        self.assertEqual({p["index"] for p in output["predictions"]}, set(range(8, 32)))
        self.assertFalse(output["fusion_computed"])
        self.assertFalse(output["temporal_lead_computed"])
        self.assertIn("not_minutes", output["daily_results"][0]["original_model"]["false_positive_unit"])

    def test_no_test_feature_or_label_enters_training_or_calibration(self):
        before = longitudinal.evaluate_records(dataset())
        changed = dataset()
        for row in changed[-1]["result"]["trial_metrics"][8:]:
            row["beta_db"] += 300
            row["mu_db"] -= 100
            row["instruction_label"] = longitudinal.LABELS[1 - longitudinal.LABELS.index(row["instruction_label"])]
        after = longitudinal.evaluate_records(changed)
        self.assertEqual(before["model"], after["model"])
        self.assertEqual(before["model_sha256"], after["model_sha256"])
        self.assertEqual(before["daily_results"][0]["calibration"], after["daily_results"][0]["calibration"])
        self.assertNotEqual(before["predictions"][0]["original_score"], after["predictions"][0]["original_score"])

    def test_calibration_changes_only_intercept_and_can_harm(self):
        entries = dataset()
        for row in entries[-1]["result"]["trial_metrics"][:8]:
            row["beta_db"] += 30
            row["mu_db"] += 30
        output = longitudinal.evaluate_records(entries)
        day = output["daily_results"][0]
        self.assertFalse(day["calibration"]["weights_refit"])
        self.assertEqual(day["calibration"]["test_trials_used"], 0)
        self.assertLess(day["balanced_accuracy_change"], 0)

    def test_unknown_manual_review_not_counted_even_when_old_included_flag_true(self):
        entries = dataset()
        calibration = entries[-1]["result"]["trial_metrics"][:8]
        targets = [r for r in calibration if r["instruction_label"] == "prepare_step"][:2]
        for row in targets:
            row["review"]["early_movement"] = "unknown"
        output = longitudinal.evaluate_records(entries)
        self.assertEqual(output["status"], "not_evaluated")
        self.assertEqual(output["predictions"], [])
        self.assertEqual(output["daily_results"][0]["calibration_included_counts"]["prepare_step"], 2)
        self.assertEqual(len(output["excluded_trials"]), 2)

    def test_insufficient_test_data_never_produces_accuracy(self):
        entries = dataset()
        quiet = [r for r in entries[-1]["result"]["trial_metrics"][8:] if r["instruction_label"] == "quiet_stand"]
        for row in quiet[:5]:
            row["automatic_qc_pass"] = False
        output = longitudinal.evaluate_records(entries)
        day = output["daily_results"][0]
        self.assertEqual(day["status"], "not_evaluated")
        self.assertNotIn("original_model", day)
        self.assertNotIn("day_equal_weight_summary", output)

    def test_duplicate_raw_and_duplicate_protocol_are_independently_rejected(self):
        for key in ("raw_sha256", "protocol_sha256"):
            entries = dataset()
            entries[-1][key] = entries[0][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                longitudinal.evaluate_records(entries)

    def test_mixed_subject_side_map_reference_or_simulation_is_rejected(self):
        changes = [("subject_id", "TEST_OTHER"), ("side", "left"), ("mapping_id", "motor16_gaitprep_v1"),
                   ("reference", {"reference_location": "右耳垂"}), ("source", "SIMULATED")]
        for key, value in changes:
            entries = dataset()
            entries[-1]["result"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                longitudinal.evaluate_records(entries)

    def test_validation_must_follow_all_development_dates(self):
        entries = dataset()
        entries[-1]["result"]["date"] = "2026-10-31"
        output = longitudinal.evaluate_records(entries)
        self.assertEqual(output["status"], "not_evaluated")
        self.assertIsNone(output["model"])

    def test_multiple_sessions_on_one_day_are_not_cherry_picked(self):
        entries = dataset()
        extra = record("2026-11-03", "validation", 99)
        extra["raw_sha256"], extra["protocol_sha256"] = _digest("different-raw"), _digest("different-protocol")
        entries.append(extra)
        output = longitudinal.evaluate_records(entries)
        self.assertEqual(output["daily_results"][0]["status"], "not_evaluated")
        self.assertEqual(output["predictions"], [])

    def test_one_development_day_is_insufficient(self):
        output = longitudinal.evaluate_records(dataset()[1:])
        self.assertEqual(output["status"], "not_evaluated")
        self.assertIsNone(output["model"])

    def test_failed_validation_day_is_retained_in_audit(self):
        entries = dataset() + [record("2026-11-04", "validation", 4)]
        entries[-1]["result"]["complete"] = False
        output = longitudinal.evaluate_records(entries)
        self.assertEqual(output["excluded_or_pending_validation_dates"], 1)
        self.assertEqual(len(output["daily_results"]), 2)
        self.assertEqual(output["daily_results"][1]["status"], "not_evaluated")

    def test_degenerate_training_is_not_reported_as_perfect_classifier(self):
        entries = dataset()
        for entry in entries[:2]:
            for row in entry["result"]["trial_metrics"]:
                row["beta_db"] = 0.0
                row["mu_db"] = 0.0
        output = longitudinal.evaluate_records(entries)
        self.assertEqual(output["status"], "not_evaluated")
        self.assertIsNone(output["model"])

    def test_calibration_and_locked_roles_cannot_be_moved_across_boundary(self):
        entries = dataset()
        entries[-1]["result"]["trial_metrics"][0]["index"] = 10
        with self.assertRaises(ValueError):
            longitudinal.evaluate_records(entries)

    def test_file_tamper_or_changed_original_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            original, analysis = base / "original", base / "analysis"
            original.mkdir(); analysis.mkdir(); (original / "capture").mkdir()
            entry = record("2026-11-03", "validation", 3)
            result = entry["result"]
            capture_protocol = dict(result, longitudinal_model_config=longitudinal.MODEL_CONFIG,
                                    longitudinal_model_config_sha256=longitudinal.config_hash())
            (original / "protocol.json").write_text(json.dumps(capture_protocol), encoding="utf-8")
            (original / "capture/raw_eg23.bin").write_bytes(b"UNIT-TEST-NOT-REAL-EEG")
            provenance = {"original_folder": str(original), "original_files": {
                name: {"sha256": longitudinal._sha(original / name)} for name in ("protocol.json", "capture/raw_eg23.bin")}}
            (analysis / "gaitprep_analysis.json").write_text(json.dumps(result), encoding="utf-8")
            (analysis / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
            (analysis / "trial_neural_metrics.csv").write_text("index\n", encoding="utf-8")
            manifest = {"version": "1.1.0", "files": {p.name: longitudinal._sha(p) for p in analysis.iterdir()}}
            (analysis / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            fake = types.SimpleNamespace(config_hash=lambda: result["analysis_config_sha256"], analyze=None)
            with mock.patch.dict(sys.modules, {"eeg_gaitprep_analysis": fake}):
                loaded = longitudinal._load_folder(analysis)
                self.assertEqual(loaded["result"]["subject_id"], "TEST_ONLY")
                (original / "capture/raw_eg23.bin").write_bytes(b"MODIFIED")
                with self.assertRaises(ValueError):
                    longitudinal._load_folder(analysis)
                (analysis / "trial_neural_metrics.csv").write_text("modified", encoding="utf-8")
                with self.assertRaises(ValueError):
                    longitudinal._load_folder(analysis)


if __name__ == "__main__":
    unittest.main()

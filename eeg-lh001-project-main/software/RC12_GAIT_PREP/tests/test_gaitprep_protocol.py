import ast
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Python"))
import eeg_gaitprep_protocol as p


class ProtocolTests(unittest.TestCase):
    def settings(self, **overrides):
        value = dict(subject_id="P001", day_id="D03", date="2026-11-10", side="right",
                     reference_site="左耳垂", mode="formal", purpose="validation")
        value.update(overrides)
        return value

    def test_both_maps_match_actual_platform_task_definitions(self):
        src = Path(p.__file__).with_name("EEG_PLATFORM_V19_1_RESEARCH.py")
        tree = ast.parse(src.read_text(encoding="utf-8"))
        tasks = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "TASKS" for t in n.targets))
        self.assertEqual(p.MAPPINGS["wide16_v1"]["channels"], tasks["广域脑电"]["channels"])
        self.assertEqual(p.MAPPINGS["motor16_gaitprep_v1"]["channels"], tasks["运动意图"]["channels"])
        self.assertEqual(p.mapping_rows()[15]["electrode"], "Cz")
        self.assertEqual(p.mapping_rows("motor16_gaitprep_v1")[2]["electrode"], "Cz")

    def test_default_and_explicit_mapping_are_saved_without_mutating_input(self):
        original = self.settings()
        result = p.validate_settings(original)
        self.assertNotIn("mapping_id", original)
        self.assertEqual(result["mapping_id"], "wide16_v1")
        self.assertEqual(result["channels"][15], "Cz")
        motor = p.validate_settings(self.settings(mapping_id="motor16_gaitprep_v1"))
        self.assertEqual(motor["channels"][2], "Cz")
        self.assertEqual(result["baseline_id"], p.BASELINE_ID)

    def test_settings_reject_unknown_ear_side_missing_fields_and_short_validation(self):
        bad = [dict(reference_site="未知"), dict(reference_site="耳垂"), dict(reference_site="左手"),
               dict(subject_id=""), dict(day_id=""), dict(date="20261110"), dict(date="2026-13-10"),
               dict(side="both"), dict(mapping_id="motor"), dict(mode="short"),
               dict(subject_id="../P001"), dict(subject_id="P"*25), dict(subject_id="小明")]
        for override in bad:
            with self.subTest(override=override), self.assertRaises(ValueError):
                p.validate_settings(self.settings(**override))

    def test_randomization_and_role_boundaries_across_many_seeds(self):
        for seed in range(100):
            trials = p.make_plan(seed, "formal", "validation")
            self.assertEqual(len(trials), 32)
            self.assertEqual([t["role"] for t in trials[:8]], ["daily_calibration"] * 8)
            self.assertEqual([t["role"] for t in trials[8:]], ["locked_test"] * 24)
            for start in range(0, 32, 4):
                self.assertEqual(Counter(t["label"] for t in trials[start:start+4]),
                                 Counter(quiet_stand=2, prepare_step=2))
                self.assertEqual({t["block"] for t in trials[start:start+4]}, {start // 4 + 1})
            for label in p.LABELS:
                self.assertEqual(sorted(t["prepare_seconds"] for t in trials[:8] if t["label"] == label),
                                 [4., 5., 5., 6.])
                self.assertEqual(Counter(t["prepare_seconds"] for t in trials[8:] if t["label"] == label),
                                 Counter({4.: 4, 5.: 4, 6.: 4}))
            self.assertTrue(all(t["index"] == i and t["complete"] is False for i, t in enumerate(trials)))
        self.assertEqual(p.make_plan(7), p.make_plan(7))
        self.assertNotEqual(p.make_plan(7), p.make_plan(8))

    def test_development_and_short_never_become_test(self):
        self.assertEqual({t["role"] for t in p.make_plan(1, "formal", "development")}, {"development"})
        short = p.make_plan(1)
        self.assertEqual({t["role"] for t in short}, {"practice"})
        for label in p.LABELS:
            self.assertEqual(sorted(t["prepare_seconds"] for t in short if t["label"] == label), [4., 4., 6., 6.])
        with self.assertRaises(ValueError):
            p.make_plan(1, "short", "validation")

    def test_exact_duration_includes_every_block_break(self):
        short, formal = p.make_plan(1), p.make_plan(1, "formal", "validation")
        self.assertEqual(p.planned_duration_seconds(short), 160)
        self.assertEqual(p.planned_duration_seconds(formal), 820)
        self.assertEqual(p.planned_duration_seconds(short, include_qc=True), 195)
        self.assertEqual(p.planned_duration_seconds(formal, include_qc=True), 855)

    def test_baseline_before_instruction_and_identical_task_screens(self):
        trials = p.make_plan(2)
        quiet = p.phase_schedule(next(t for t in trials if t["label"] == "quiet_stand"))
        prep = p.phase_schedule(next(t for t in trials if t["label"] == "prepare_step"))
        self.assertEqual([s["phase"] for s in quiet],
                         ["settle", "baseline", "cue", "preparation", "go", "recovery"])
        for i in (0, 1, 3, 4):
            self.assertEqual(quiet[i]["center_text"], prep[i]["center_text"])
        self.assertEqual(quiet[1]["center_text"], "+")
        self.assertTrue(quiet[-1]["manual_gate"])

    def test_unreviewed_does_not_assert_clean_data(self):
        plan = p.make_plan(1)
        rows = p.blank_reviews(plan)
        self.assertEqual(set(rows[0]), set(p.REVIEW_FIELDS))
        for row in rows:
            self.assertEqual(row["decision"], "unreviewed")
            for key in ("task_compliance", "early_movement", "eye_head_jaw_motion", "signal_issue"):
                self.assertEqual(row[key], "unknown")
        rows[0]["signal_issue"] = "yes"
        self.assertEqual(plan[0]["review"]["signal_issue"], "unknown")

    def test_primary_qc_only_requires_cz_and_instructions_explain_reset(self):
        self.assertEqual(p.ACQUISITION_REQUIREMENTS["qc_required_electrodes"], ["Cz"])
        self.assertEqual(p.ACQUISITION_REQUIREMENTS["qc_auxiliary_electrodes"], ["C3", "C4"])
        self.assertEqual(p.ACQUISITION_REQUIREMENTS["afe_pga_gain"], 12)
        self.assertFalse(p.ACQUISITION_REQUIREMENTS["rld_enabled"])
        text = p.instruction_text("left")
        for phrase in ("左脚", "地面起始标记", "复位", "至少60秒", "不适立即停止"):
            self.assertIn(phrase, text)


if __name__ == "__main__":
    unittest.main()

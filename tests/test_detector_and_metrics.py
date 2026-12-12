"""Tests for the generator, metrics, baseline and end-to-end detector."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from log_miner import LogAnomalyDetector, baseline_flags, generate_dataset  # noqa: E402
from log_miner.generator import ANOMALY_TYPES, RARE_TEMPLATES  # noqa: E402
from log_miner.metrics import (  # noqa: E402
    per_type_recall,
    pr_auc,
    precision_recall_f1,
    roc_auc,
)


class TestGenerator(unittest.TestCase):
    def test_deterministic_for_fixed_seed(self):
        a = generate_dataset(60, seed=42, anomaly_rate=0.2)
        b = generate_dataset(60, seed=42, anomaly_rate=0.2)
        self.assertEqual([r.line for r in a], [r.line for r in b])
        self.assertEqual([r.label for r in a], [r.label for r in b])

    def test_training_split_has_no_anomalies(self):
        records = generate_dataset(300, seed=1, anomaly_rate=0.0)
        self.assertTrue(all(r.label == 0 for r in records))
        self.assertFalse(any(r.true_template in RARE_TEMPLATES
                             for r in records))

    def test_all_anomaly_types_are_injected(self):
        records = generate_dataset(3000, seed=2, anomaly_rate=0.3)
        seen = {r.anomaly_type for r in records if r.label == 1}
        self.assertEqual(seen, set(ANOMALY_TYPES))
        prevalence = np.mean([r.label for r in records])
        self.assertGreater(prevalence, 0.005)
        self.assertLess(prevalence, 0.10)

    def test_sessions_share_trace_id(self):
        records = generate_dataset(50, seed=3, anomaly_rate=0.0)
        by_session = {}
        for r in records:
            by_session.setdefault(r.session_id, set()).add(r.trace_id)
        self.assertTrue(all(len(v) == 1 for v in by_session.values()))


class TestMetrics(unittest.TestCase):
    def test_precision_recall_f1_hand_computed(self):
        m = precision_recall_f1([1, 1, 0, 0, 1], [1, 0, 1, 0, 1])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (2, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["f1"], 2 / 3)

    def test_roc_auc_perfect_and_reversed(self):
        y = [0, 0, 1, 1]
        self.assertAlmostEqual(roc_auc(y, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc(y, [0.9, 0.8, 0.2, 0.1]), 0.0)

    def test_roc_auc_with_ties(self):
        # One positive tied with one negative, above the other negative:
        # AUC = (0.5 + 1) / 2 = 0.75.
        self.assertAlmostEqual(roc_auc([0, 0, 1], [0.5, 0.1, 0.5]), 0.75)
        self.assertAlmostEqual(roc_auc([0, 1], [0.5, 0.5]), 0.5)

    def test_pr_auc_perfect_and_random_level(self):
        self.assertAlmostEqual(pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        # Constant scores: average precision equals prevalence-ish ordering.
        self.assertLess(pr_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.75)

    def test_per_type_recall(self):
        result = per_type_recall([True, False, True, True],
                                 ["a", "a", "b", None])
        self.assertAlmostEqual(result["a"]["recall"], 0.5)
        self.assertEqual(result["b"]["detected"], 1)


class TestBaseline(unittest.TestCase):
    def test_flags_error_and_5xx_only(self):
        lines = [
            "2026-12-01T10:00:00 ERROR payments trace=aa upstream error "
            "status 502 latency_ms=900 bytes=340",
            "2026-12-01T10:00:01 INFO api-gateway trace=bb request completed "
            "status=503 user=u1 latency_ms=50 bytes=400",
            "2026-12-01T10:00:02 WARN auth trace=cc login failed "
            "latency_ms=20 bytes=300",
            "2026-12-01T10:00:03 INFO orders trace=dd order created "
            "latency_ms=60000 bytes=999999",  # latency/size: baseline blind
        ]
        self.assertEqual(list(baseline_flags(lines)), [1.0, 1.0, 0.0, 0.0])


class TestDetectorEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = generate_dataset(2500, seed=11, anomaly_rate=0.0)
        cls.val = generate_dataset(900, seed=12, anomaly_rate=0.14)
        cls.test = generate_dataset(1200, seed=13, anomaly_rate=0.14)
        cls.detector = LogAnomalyDetector().fit([r.line for r in cls.train])
        cls.detector.tune([r.line for r in cls.val],
                          [r.label for r in cls.val])

    def test_scores_in_unit_interval(self):
        scores = self.detector.score([r.line for r in self.test[:500]])
        self.assertTrue(np.all(scores >= 0.0))
        self.assertTrue(np.all(scores <= 1.0))

    def test_detector_beats_baseline_on_f1(self):
        labels = np.array([r.label for r in self.test])
        lines = [r.line for r in self.test]
        det = precision_recall_f1(labels, self.detector.predict(lines))
        base = precision_recall_f1(labels, baseline_flags(lines) >= 0.5)
        self.assertGreater(det["f1"], 0.75)
        self.assertGreater(det["f1"], base["f1"] + 0.15)

    def test_flags_injected_rare_template_line(self):
        rare = next(r for r in self.test if r.anomaly_type == "rare_template")
        components = self.detector.score_components([rare.line])
        # Never mined in training -> maximal rarity component.
        self.assertEqual(components["cluster_ids"][0], -1)
        self.assertEqual(components["rarity"][0], 1.0)
        self.assertGreaterEqual(self.detector.score([rare.line])[0],
                                self.detector.threshold)

    def test_flags_latency_spike_line(self):
        spikes = [r for r in self.test if r.anomaly_type == "latency_spike"]
        scores = self.detector.score([r.line for r in spikes])
        self.assertGreater(np.mean(scores >= self.detector.threshold), 0.7)

    def test_normal_lines_mostly_unflagged(self):
        normal = [r.line for r in self.test if r.label == 0]
        flagged = self.detector.predict(normal)
        self.assertLess(flagged.mean(), 0.02)


if __name__ == "__main__":
    unittest.main()

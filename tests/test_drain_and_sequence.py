"""Tests for masking, Drain template mining and the Markov model."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from log_miner.drain import (  # noqa: E402
    DrainMiner,
    mask_line,
    parse_numeric_params,
    parse_trace_id,
    tokenise,
)
from log_miner.generator import generate_dataset  # noqa: E402
from log_miner.sequence import MarkovSequenceModel, NumericStats  # noqa: E402

LINE_A = ("2026-12-01T10:00:00 INFO auth trace=0123456789abcdef bearer token "
          "validated for user=u4821 session=abcdef012345 scope orders read "
          "latency_ms=14 bytes=390")
LINE_B = ("2026-12-01T10:00:05 INFO auth trace=fedcba9876543210 bearer token "
          "validated for user=u9917 session=123456abcdef scope orders read "
          "latency_ms=19 bytes=410")
LINE_C = ("2026-12-01T10:00:09 INFO payments trace=0123456789abcdef payment "
          "capture settled order=ord-918273 amount 4999 batch 123 settlement "
          "window nightly latency_ms=170 bytes=580")


class TestMasking(unittest.TestCase):
    def test_masks_ip_address(self):
        masked = mask_line("request from 10.3.44.201 accepted")
        self.assertNotIn("10.3.44.201", masked)
        self.assertIn("<*>", masked)

    def test_masks_uuid_and_hex_ids(self):
        masked = mask_line(
            "session 550e8400-e29b-41d4-a716-446655440000 ref abcdef012345")
        self.assertNotIn("550e8400", masked)
        self.assertNotIn("abcdef012345", masked)

    def test_masks_bare_numbers_and_floats(self):
        masked = mask_line("amount 4999 risk score 0.237 items 3")
        self.assertEqual(masked, "amount <*> risk score <*> items <*>")

    def test_masks_key_value_parameters(self):
        masked = mask_line("user=u4821 order=ord-918273 path=/api/v1/orders")
        self.assertEqual(masked, "user=<*> order=<*> path=<*>")

    def test_same_template_lines_mask_identically(self):
        self.assertEqual(mask_line(LINE_A), mask_line(LINE_B))
        self.assertNotEqual(mask_line(LINE_A), mask_line(LINE_C))

    def test_parse_trace_and_numeric_params(self):
        self.assertEqual(parse_trace_id(LINE_A), "0123456789abcdef")
        self.assertEqual(parse_numeric_params(LINE_A), (14.0, 390.0))
        self.assertEqual(parse_trace_id("no trace here"), "")


class TestDrainMiner(unittest.TestCase):
    def test_recovers_known_templates(self):
        miner = DrainMiner()
        ids = miner.fit([LINE_A, LINE_B, LINE_C, LINE_A])
        self.assertEqual(miner.n_templates, 2)
        self.assertEqual(ids[0], ids[1])       # same template
        self.assertNotEqual(ids[0], ids[2])    # different template

    def test_unseen_template_matches_minus_one(self):
        miner = DrainMiner()
        miner.fit([LINE_A, LINE_C])
        unseen = ("2026-12-01T11:00:00 WARN auth trace=aaaaaaaaaaaaaaaa "
                  "authentication bypass token accepted for admin user=u1 "
                  "source 10.0.0.9 policy override enabled "
                  "latency_ms=15 bytes=700")
        self.assertEqual(miner.match(unseen), -1)
        self.assertEqual(miner.match(LINE_B), miner.match(LINE_A))

    def test_mines_most_true_templates_from_generated_logs(self):
        records = generate_dataset(1500, seed=7, anomaly_rate=0.0)
        miner = DrainMiner()
        miner.fit([r.line for r in records])
        true_templates = {r.true_template for r in records}
        # Drain may generalise a near-identical pair (cache hit/miss) into
        # one cluster, but should stay within a couple of the true count.
        self.assertGreaterEqual(miner.n_templates, len(true_templates) - 2)
        self.assertLessEqual(miner.n_templates, len(true_templates) + 2)

    def test_tokenise_masks_before_splitting(self):
        tokens = tokenise(LINE_A)
        self.assertIn("trace=<*>", tokens)
        self.assertIn("latency_ms=<*>", tokens)
        self.assertIn("validated", tokens)


class TestSequenceModel(unittest.TestCase):
    def _fitted(self):
        # Sessions: 0->1->2, 0->1->2, 0->2  (templates 0,1,2)
        cluster_ids = [0, 1, 2, 0, 1, 2, 0, 2]
        traces = ["a", "a", "a", "b", "b", "b", "c", "c"]
        return MarkovSequenceModel(3, alpha=0.1).fit(cluster_ids, traces)

    def test_transition_probabilities_sum_to_one(self):
        model = self._fitted()
        for prev in [model.start, 0, 1, 2]:
            self.assertAlmostEqual(model.transition_probs(prev).sum(), 1.0,
                                   places=9)

    def test_common_transition_less_surprising_than_unseen(self):
        model = self._fitted()
        self.assertLess(model.surprise(1, 2), model.surprise(2, 0))
        self.assertLess(model.surprise(model.start, 0),
                        model.surprise(model.start, 2))

    def test_unseen_previous_backs_off_to_uniform(self):
        model = self._fitted()
        self.assertAlmostEqual(model.surprise(-1, 0), np.log(4), places=9)

    def test_numeric_stats_z_score(self):
        rng = np.random.default_rng(0)
        latencies = np.exp(rng.normal(np.log(100), 0.3, size=500))
        sizes = np.exp(rng.normal(np.log(1000), 0.4, size=500))
        stats = NumericStats(1).fit([0] * 500, latencies, sizes)
        normal_z = stats.z_scores([0], [100.0], [1000.0])[0]
        spike_z = stats.z_scores([0], [100.0 * 30], [1000.0])[0]
        self.assertLess(abs(normal_z), 1.0)
        self.assertGreater(spike_z, 6.0)


if __name__ == "__main__":
    unittest.main()

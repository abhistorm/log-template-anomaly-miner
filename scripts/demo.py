"""End-to-end demo: generate -> mine -> tune on validation -> test once.

All data is synthetic (see log_miner/generator.py).  Writes
``docs/results.json`` and exactly three figures into ``docs/images/``.
Fixed seeds throughout, so the numbers in the README reproduce exactly.

Run from the project root:  python3 scripts/demo.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from log_miner import (  # noqa: E402
    LogAnomalyDetector,
    baseline_flags,
    evaluate_scores,
    generate_dataset,
    mask_line,
    per_type_recall,
)
from log_miner.generator import TEMPLATES  # noqa: E402
from log_miner.plotting import (  # noqa: E402
    plot_per_type_recall,
    plot_pr_curve,
    plot_score_distributions,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
IMAGES = DOCS / "images"

TRAIN_SESSIONS, VAL_SESSIONS, TEST_SESSIONS = 8000, 2500, 4000
ANOMALY_RATE = 0.14  # fraction of val/test sessions with one injected anomaly


def _lines(records):
    return [r.line for r in records]


def _labels(records):
    return np.array([r.label for r in records])


def template_mining_quality(detector, train_records) -> dict:
    """Compare mined clusters against the known true templates.

    * exact-match recovery: fraction of true templates whose masked form is
      exactly one of the mined templates;
    * purity: line-weighted fraction of training lines whose cluster's
      majority true template equals the line's own true template.
    """
    mined = set(detector.miner.templates())
    # Masked form of each true template, taken from a real generated line.
    true_masked = {}
    for record in train_records:
        true_masked.setdefault(record.true_template, mask_line(record.line))
    recovered = sum(1 for masked in true_masked.values() if masked in mined)

    cluster_majority = {}
    by_cluster = defaultdict(Counter)
    for cid, record in zip(detector.train_cluster_ids, train_records):
        by_cluster[int(cid)][record.true_template] += 1
    for cid, counter in by_cluster.items():
        cluster_majority[cid] = counter.most_common(1)[0][0]
    pure = sum(1 for cid, record in zip(detector.train_cluster_ids, train_records)
               if cluster_majority[int(cid)] == record.true_template)

    return {
        "true_templates_in_train": len(true_masked),
        "true_templates_defined": len(TEMPLATES),
        "mined_templates": detector.miner.n_templates,
        "exact_match_recovered": recovered,
        "exact_match_rate": recovered / len(true_masked),
        "cluster_purity": pure / len(train_records),
    }


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic datasets (fixed seeds) ...")
    train = generate_dataset(TRAIN_SESSIONS, seed=101, anomaly_rate=0.0)
    val = generate_dataset(VAL_SESSIONS, seed=202, anomaly_rate=ANOMALY_RATE)
    test = generate_dataset(TEST_SESSIONS, seed=303, anomaly_rate=ANOMALY_RATE)
    for name, split in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name}: {len(split)} lines, "
              f"{int(_labels(split).sum())} anomalous "
              f"({100 * _labels(split).mean():.2f}%)")

    print("Fitting detector on normal-only training lines ...")
    detector = LogAnomalyDetector()
    detector.fit(_lines(train))
    mining = template_mining_quality(detector, train)
    print(f"  mined {mining['mined_templates']} templates; recovered "
          f"{mining['exact_match_recovered']}/{mining['true_templates_in_train']} "
          f"true templates exactly; purity {mining['cluster_purity']:.4f}")

    print("Tuning weights + threshold on validation ...")
    tuning = detector.tune(_lines(val), _labels(val))
    print(f"  weights (rarity, transition, numeric) = {detector.weights}, "
          f"threshold = {detector.threshold:.4f}, "
          f"validation F1 = {tuning['validation_metrics']['f1']:.4f}")

    print("Evaluating once on the test split ...")
    test_labels = _labels(test)
    test_scores = detector.score(_lines(test))
    detector_metrics = evaluate_scores(test_labels, test_scores,
                                       detector.threshold)
    baseline_scores = baseline_flags(_lines(test))
    baseline_metrics = evaluate_scores(test_labels, baseline_scores, 0.5)

    test_types = [r.anomaly_type for r in test]
    detector_per_type = per_type_recall(test_scores >= detector.threshold,
                                        test_types)
    baseline_per_type = per_type_recall(baseline_scores >= 0.5, test_types)

    # One real example line per category, for the README.
    examples = {"normal": next(r.line for r in test if r.label == 0)}
    for atype in detector_per_type:
        examples[atype] = next(r.line for r in test
                               if r.anomaly_type == atype)

    results = {
        "data": "synthetic (generated in log_miner/generator.py, fixed seeds)",
        "scoring_unit": "per log line",
        "dataset": {
            "train_sessions": TRAIN_SESSIONS,
            "validation_sessions": VAL_SESSIONS,
            "test_sessions": TEST_SESSIONS,
            "train_lines": len(train),
            "validation_lines": len(val),
            "test_lines": len(test),
            "total_lines": len(train) + len(val) + len(test),
            "validation_anomalous_lines": int(_labels(val).sum()),
            "test_anomalous_lines": int(test_labels.sum()),
            "test_anomaly_prevalence": float(test_labels.mean()),
            "anomalous_session_rate_val_test": ANOMALY_RATE,
            "services": 6,
        },
        "template_mining": mining,
        "tuning": {
            "weights_rarity_transition_numeric": list(detector.weights),
            "threshold": detector.threshold,
            "validation": tuning["validation_metrics"],
        },
        "test_detector": detector_metrics,
        "test_baseline_keyword": baseline_metrics,
        "test_per_type_recall_detector": detector_per_type,
        "test_per_type_recall_baseline": baseline_per_type,
        "example_lines": examples,
        "mined_templates": detector.miner.templates(),
    }

    (DOCS / "results.json").write_text(json.dumps(results, indent=2) + "\n")

    plot_score_distributions(test_scores, test_labels, detector.threshold,
                             IMAGES / "score_distributions.png")
    plot_pr_curve(test_labels, test_scores,
                  (baseline_metrics["recall"], baseline_metrics["precision"]),
                  IMAGES / "precision_recall.png")
    plot_per_type_recall(detector_per_type, baseline_per_type,
                         IMAGES / "per_type_recall.png")

    print("\n=== Test results (synthetic data) ===")
    for name, m in [("detector", detector_metrics),
                    ("baseline", baseline_metrics)]:
        print(f"{name:9s} P={m['precision']:.4f} R={m['recall']:.4f} "
              f"F1={m['f1']:.4f} ROC-AUC={m['roc_auc']:.4f} "
              f"PR-AUC={m['pr_auc']:.4f} "
              f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})")
    print("Per-type recall (detector / baseline):")
    for atype, info in detector_per_type.items():
        print(f"  {atype:20s} {info['recall']:.4f} / "
              f"{baseline_per_type[atype]['recall']:.4f} "
              f"({info['detected']}/{info['lines']} lines)")
    print(f"\nWrote {DOCS / 'results.json'} and 3 figures in {IMAGES}")


if __name__ == "__main__":
    main()

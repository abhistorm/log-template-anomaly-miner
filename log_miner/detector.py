"""Combined unsupervised anomaly detector.

Training uses **normal lines only** (no labels): mine templates with Drain,
learn template frequencies, Markov transition probabilities and per-template
numeric statistics.  Each new line then gets three normalised components in
[0, 1]:

* **rarity**    -- ``-log(template frequency)`` capped; a template never
  mined in training scores 1.0 (rare-template anomalies).
* **transition** -- Markov surprise ``-log P(template | previous template
  in the same trace)`` capped (sequence violations).
* **numeric**   -- how far the line's latency/bytes z-score (against its
  own template's log-space distribution) exceeds 2 sigma, capped
  (latency spikes, exfiltration).

The anomaly score is a weighted sum of the three.  Weights and the decision
threshold are selected on the **validation** split only (small grid search
maximising F1); the test split is touched exactly once, for reporting.
"""

from __future__ import annotations

import numpy as np

from .drain import DrainMiner, parse_numeric_params, parse_trace_id
from .metrics import precision_recall_f1
from .sequence import MarkovSequenceModel, NumericStats

# Caps used to normalise each raw component into [0, 1].
_RARITY_CAP = 12.0
_TRANSITION_CAP = 12.0
_NUMERIC_Z_OFFSET = 2.0
_NUMERIC_Z_CAP = 6.0

# Candidate (rarity, transition, numeric) weightings tried on validation.
_WEIGHT_GRID = [
    (0.30, 0.35, 0.35),
    (0.40, 0.30, 0.30),
    (0.25, 0.45, 0.30),
    (0.25, 0.30, 0.45),
    (0.34, 0.33, 0.33),
    (0.20, 0.40, 0.40),
    (0.45, 0.35, 0.20),
    (0.20, 0.30, 0.50),
]


class LogAnomalyDetector:
    """Drain + Markov + numeric-z anomaly detector (per-line scoring)."""

    def __init__(self, sim_threshold: float = 0.75, alpha: float = 0.1):
        self.miner = DrainMiner(sim_threshold=sim_threshold)
        self.alpha = alpha
        self.markov: MarkovSequenceModel | None = None
        self.numeric: NumericStats | None = None
        self.template_freq: np.ndarray | None = None
        self.weights = (0.30, 0.35, 0.35)
        self.threshold = 0.30

    # ------------------------------------------------------------------ fit
    def fit(self, lines) -> "LogAnomalyDetector":
        """Learn templates/frequencies/transitions/numeric stats.

        ``lines`` must be normal traffic (the training split).  Returns the
        cluster id assigned to each training line via ``train_cluster_ids``.
        """
        lines = list(lines)
        cluster_ids = np.array(self.miner.fit(lines))
        self.train_cluster_ids = cluster_ids
        n = self.miner.n_templates
        counts = np.bincount(cluster_ids, minlength=n).astype(float)
        self.template_freq = counts / counts.sum()
        trace_ids = [parse_trace_id(line) for line in lines]
        self.markov = MarkovSequenceModel(n, alpha=self.alpha).fit(
            cluster_ids, trace_ids)
        latencies, sizes = zip(*(parse_numeric_params(line) for line in lines))
        self.numeric = NumericStats(n).fit(cluster_ids, latencies, sizes)
        return self

    # ------------------------------------------------------------- scoring
    def score_components(self, lines) -> dict[str, np.ndarray]:
        """The three normalised score components for each line."""
        if self.markov is None or self.numeric is None:
            raise RuntimeError("detector is not fitted")
        lines = list(lines)
        cluster_ids = np.array(self.miner.match_many(lines))
        trace_ids = [parse_trace_id(line) for line in lines]
        latencies, sizes = zip(*(parse_numeric_params(line) for line in lines))

        # Rarity: unseen templates are maximally rare.
        rarity = np.ones(len(lines))
        known = cluster_ids >= 0
        rarity[known] = np.minimum(
            -np.log(np.maximum(self.template_freq[cluster_ids[known]], 1e-12)),
            _RARITY_CAP) / _RARITY_CAP

        transition = np.minimum(
            self.markov.surprises(cluster_ids, trace_ids),
            _TRANSITION_CAP) / _TRANSITION_CAP

        z = self.numeric.z_scores(cluster_ids, latencies, sizes)
        numeric = np.minimum(np.maximum(z - _NUMERIC_Z_OFFSET, 0.0),
                             _NUMERIC_Z_CAP) / _NUMERIC_Z_CAP

        return {"rarity": rarity, "transition": transition,
                "numeric": numeric, "cluster_ids": cluster_ids}

    @staticmethod
    def combine(components: dict, weights) -> np.ndarray:
        w_r, w_t, w_n = weights
        return (w_r * components["rarity"]
                + w_t * components["transition"]
                + w_n * components["numeric"])

    def score(self, lines, weights=None) -> np.ndarray:
        """Anomaly score in [0, 1] for each line (higher = more anomalous)."""
        return self.combine(self.score_components(lines),
                            weights or self.weights)

    def predict(self, lines, threshold=None) -> np.ndarray:
        """Boolean anomaly flags at the chosen threshold."""
        return self.score(lines) >= (self.threshold if threshold is None
                                     else threshold)

    # ------------------------------------------------- validation tuning
    def tune(self, lines, labels) -> dict:
        """Grid-search weights + threshold on validation data (max F1).

        Every distinct validation score is tried as a threshold (exact
        sweep via cumulative TP/FP counts).  Ties in F1 are broken towards
        higher precision.
        """
        labels = np.asarray(labels).astype(bool)
        components = self.score_components(lines)
        best = None
        for weights in _WEIGHT_GRID:
            scores = self.combine(components, weights)
            # Vectorised threshold sweep: sort by score descending and use
            # cumulative TP/FP counts, so every possible threshold (each
            # distinct score) is evaluated exactly.
            order = np.argsort(-scores, kind="mergesort")
            y_sorted = labels[order]
            tp = np.cumsum(y_sorted)
            fp = np.cumsum(~y_sorted)
            precision = tp / np.maximum(tp + fp, 1)
            recall = tp / max(int(labels.sum()), 1)
            f1 = np.where(precision + recall > 0,
                          2 * precision * recall
                          / np.maximum(precision + recall, 1e-12), 0.0)
            # Best F1; ties broken towards higher precision.
            best_f1 = f1.max()
            idx = np.flatnonzero(f1 >= best_f1 - 1e-12)
            idx = idx[np.argmax(precision[idx])]
            threshold = float(scores[order[idx]])
            metrics = precision_recall_f1(labels, scores >= threshold)
            key = (metrics["f1"], metrics["precision"])
            if best is None or key > best[0]:
                best = (key, weights, threshold, metrics)
        _, self.weights, self.threshold, val_metrics = best
        return {"weights": self.weights, "threshold": self.threshold,
                "validation_metrics": val_metrics}

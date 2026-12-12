"""Markov sequence model over mined template ids + numeric statistics.

Two kinds of "normal behaviour" are learned from the normal-only training
split:

* **Transition model** -- a first-order Markov chain over template ids
  within a session (trace id).  ``P(next | current)`` is estimated with
  add-alpha smoothing; a synthetic ``START`` state models session beginnings
  and an extra ``UNSEEN`` symbol absorbs templates never mined in training.
  The surprise ``-log P(current | previous)`` is high for sequence
  violations (duplicated/skipped steps, payment before auth, ...).
* **Numeric parameter statistics** -- per-template mean/std of
  ``log(latency_ms)`` and ``log(bytes)``.  A line whose latency or size is
  many standard deviations above its template's norm (latency spike,
  exfiltration-sized response) gets a large z-score.  Log space is used
  because both quantities are roughly log-normal.
"""

from __future__ import annotations

import math

import numpy as np


class MarkovSequenceModel:
    """First-order Markov chain over template ids with add-alpha smoothing.

    Symbol layout: ``0..V-1`` are mined templates, ``V`` is UNSEEN (a line
    whose template was never mined in training) and ``V+1`` is START, which
    only ever appears as a *previous* symbol.
    """

    def __init__(self, n_templates: int, alpha: float = 0.1):
        self.n_templates = n_templates
        self.alpha = alpha
        self.unseen = n_templates
        self.start = n_templates + 1
        # counts[prev, curr]; curr ranges over templates + UNSEEN.
        self.counts = np.zeros((n_templates + 2, n_templates + 1),
                               dtype=np.float64)
        self._log_probs: np.ndarray | None = None

    def _symbol(self, cluster_id: int) -> int:
        return cluster_id if cluster_id >= 0 else self.unseen

    def fit(self, cluster_ids, trace_ids) -> "MarkovSequenceModel":
        """Count transitions between consecutive lines of the same trace."""
        prev_by_trace: dict[str, int] = {}
        for cid, trace in zip(cluster_ids, trace_ids):
            curr = self._symbol(int(cid))
            prev = prev_by_trace.get(trace, self.start)
            self.counts[prev, curr] += 1.0
            prev_by_trace[trace] = curr
        smoothed = self.counts + self.alpha
        probs = smoothed / smoothed.sum(axis=1, keepdims=True)
        self._log_probs = np.log(probs)
        return self

    def transition_probs(self, prev_id: int) -> np.ndarray:
        """Full probability distribution over the next symbol given prev."""
        if self._log_probs is None:
            raise RuntimeError("model is not fitted")
        prev = self.start if prev_id == self.start else self._symbol(prev_id)
        return np.exp(self._log_probs[prev])

    def surprise(self, prev_id: int, curr_id: int) -> float:
        """``-log P(curr | prev)``; ``prev_id`` may be ``self.start``.

        When the previous line itself had an unseen template there is no
        learned row to consult, so we back off to a uniform distribution --
        the line *after* an anomaly should not automatically look anomalous.
        """
        if self._log_probs is None:
            raise RuntimeError("model is not fitted")
        if prev_id == self.unseen or prev_id == -1:
            return math.log(self.n_templates + 1)
        prev = self.start if prev_id == self.start else prev_id
        return float(-self._log_probs[prev, self._symbol(curr_id)])

    def surprises(self, cluster_ids, trace_ids) -> np.ndarray:
        """Per-line transition surprise, resetting at each new trace."""
        out = np.empty(len(cluster_ids), dtype=np.float64)
        prev_by_trace: dict[str, int] = {}
        for i, (cid, trace) in enumerate(zip(cluster_ids, trace_ids)):
            prev = prev_by_trace.get(trace, self.start)
            out[i] = self.surprise(prev, int(cid))
            prev_by_trace[trace] = int(cid)
        return out


class NumericStats:
    """Per-template log-space mean/std for latency and byte count."""

    def __init__(self, n_templates: int, std_floor: float = 0.15):
        self.n_templates = n_templates
        self.std_floor = std_floor
        self.latency_mean = np.zeros(n_templates)
        self.latency_std = np.ones(n_templates)
        self.bytes_mean = np.zeros(n_templates)
        self.bytes_std = np.ones(n_templates)
        self.global_latency = (0.0, 1.0)
        self.global_bytes = (0.0, 1.0)

    def fit(self, cluster_ids, latencies, sizes) -> "NumericStats":
        cluster_ids = np.asarray(cluster_ids)
        log_lat = np.log(np.maximum(np.asarray(latencies, dtype=float), 1.0))
        log_bytes = np.log(np.maximum(np.asarray(sizes, dtype=float), 1.0))
        self.global_latency = (float(log_lat.mean()),
                               max(float(log_lat.std()), self.std_floor))
        self.global_bytes = (float(log_bytes.mean()),
                             max(float(log_bytes.std()), self.std_floor))
        for cid in range(self.n_templates):
            mask = cluster_ids == cid
            if mask.sum() >= 5:
                self.latency_mean[cid] = log_lat[mask].mean()
                self.latency_std[cid] = max(log_lat[mask].std(), self.std_floor)
                self.bytes_mean[cid] = log_bytes[mask].mean()
                self.bytes_std[cid] = max(log_bytes[mask].std(), self.std_floor)
            else:  # too few samples: fall back to global statistics
                self.latency_mean[cid], self.latency_std[cid] = self.global_latency
                self.bytes_mean[cid], self.bytes_std[cid] = self.global_bytes
        return self

    def z_scores(self, cluster_ids, latencies, sizes) -> np.ndarray:
        """Max of latency/bytes z-scores (only the upward tail matters)."""
        cluster_ids = np.asarray(cluster_ids)
        log_lat = np.log(np.maximum(np.asarray(latencies, dtype=float), 1.0))
        log_bytes = np.log(np.maximum(np.asarray(sizes, dtype=float), 1.0))
        known = cluster_ids >= 0
        safe = np.where(known, cluster_ids, 0)
        lat_mean = np.where(known, self.latency_mean[safe], self.global_latency[0])
        lat_std = np.where(known, self.latency_std[safe], self.global_latency[1])
        byt_mean = np.where(known, self.bytes_mean[safe], self.global_bytes[0])
        byt_std = np.where(known, self.bytes_std[safe], self.global_bytes[1])
        z_lat = (log_lat - lat_mean) / lat_std
        z_bytes = (log_bytes - byt_mean) / byt_std
        return np.maximum(z_lat, z_bytes)

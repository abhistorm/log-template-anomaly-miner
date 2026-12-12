"""Figures for the demo, drawn from the actual run data (matplotlib)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .metrics import pr_curve  # noqa: E402

_LABELS = {
    "rare_template": "Rare template",
    "sequence_violation": "Sequence\nviolation",
    "latency_spike": "Latency\nspike",
    "error_burst": "Error\nburst",
    "exfiltration": "Exfiltration",
}


def plot_score_distributions(scores, labels, threshold, path):
    """Histogram of anomaly scores for normal vs anomalous test lines."""
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(bool)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bins = np.linspace(0, 1, 51)
    ax.hist(scores[~labels], bins=bins, alpha=0.75, label="Normal lines",
            color="#3b7dd8")
    ax.hist(scores[labels], bins=bins, alpha=0.85, label="Anomalous lines",
            color="#d64541")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.2,
               label=f"Threshold = {threshold:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("Anomaly score")
    ax.set_ylabel("Lines (log scale)")
    ax.set_title("Test anomaly-score distributions (synthetic logs)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_pr_curve(labels, scores, baseline_point, path):
    """Precision-recall curve for the detector + baseline operating point."""
    recall, precision = pr_curve(labels, scores)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(recall, precision, color="#3b7dd8", linewidth=2,
            label="Drain + Markov detector")
    ax.scatter([baseline_point[0]], [baseline_point[1]], color="#d64541",
               s=70, zorder=5, label="Keyword baseline (ERROR / 5xx)")
    prevalence = float(np.mean(labels))
    ax.axhline(prevalence, color="grey", linestyle=":", linewidth=1.2,
               label=f"Random (prevalence = {prevalence:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curve on the test split (synthetic logs)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_type_recall(detector_recall: dict, baseline_recall: dict, path):
    """Grouped bars: per-anomaly-type recall, detector vs baseline."""
    types = [t for t in _LABELS if t in detector_recall]
    x = np.arange(len(types))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.bar(x - width / 2, [detector_recall[t]["recall"] for t in types],
           width, label="Drain + Markov detector", color="#3b7dd8")
    ax.bar(x + width / 2, [baseline_recall[t]["recall"] for t in types],
           width, label="Keyword baseline (ERROR / 5xx)", color="#d64541")
    for i, t in enumerate(types):
        ax.text(i - width / 2, detector_recall[t]["recall"] + 0.02,
                f"{detector_recall[t]['recall']:.2f}", ha="center", fontsize=9)
        ax.text(i + width / 2, baseline_recall[t]["recall"] + 0.02,
                f"{baseline_recall[t]['recall']:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([_LABELS[t] for t in types])
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.12)
    ax.set_title("Per-anomaly-type recall on the test split (synthetic logs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

"""Log template anomaly miner.

Unsupervised anomaly detection on (synthetic) microservice logs: Drain-style
template mining from scratch, a Markov sequence model over template ids,
per-template numeric parameter statistics, and a combined anomaly score.
No scikit-learn / SciPy -- numpy + matplotlib + stdlib only.
"""

from .baseline import baseline_flags
from .detector import LogAnomalyDetector
from .drain import DrainMiner, mask_line, tokenise
from .generator import ANOMALY_TYPES, TEMPLATES, generate_dataset
from .metrics import evaluate_scores, per_type_recall, pr_auc, roc_auc
from .sequence import MarkovSequenceModel, NumericStats

__all__ = [
    "ANOMALY_TYPES",
    "TEMPLATES",
    "DrainMiner",
    "LogAnomalyDetector",
    "MarkovSequenceModel",
    "NumericStats",
    "baseline_flags",
    "evaluate_scores",
    "generate_dataset",
    "mask_line",
    "per_type_recall",
    "pr_auc",
    "roc_auc",
    "tokenise",
]

__version__ = "1.0.0"

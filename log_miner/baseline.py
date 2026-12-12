"""Keyword / error-rule baseline detector.

This is the detector most teams start with: grep for ERROR lines and 5xx
status codes.  It is included as an honest comparison point -- it catches
error bursts, but by construction it cannot see sequence violations,
latency spikes, exfiltration-sized responses, or suspicious-but-not-error
templates (auth bypass attempts are WARN, config dumps are INFO).
"""

from __future__ import annotations

import re

import numpy as np

_ERROR_RE = re.compile(r"\bERROR\b")
_STATUS_5XX_RE = re.compile(r"status[= ]5\d\d\b")


def baseline_flags(lines) -> np.ndarray:
    """1.0 for lines matching the ERROR / 5xx rule, else 0.0."""
    return np.array(
        [1.0 if (_ERROR_RE.search(line) or _STATUS_5XX_RE.search(line)) else 0.0
         for line in lines],
        dtype=float,
    )

"""Drain-style log template mining, implemented from scratch.

Drain (He et al., "Drain: An Online Log Parsing Approach with Fixed Depth
Tree", ICWS 2017) parses a log line into a template (constant tokens) plus
parameters (variable tokens).  This implementation follows the same idea:

1. **Masking** -- regex rules replace obviously-variable substrings
   (timestamps, trace ids, IPs, UUIDs/hex ids, ``key=value`` values and bare
   numbers) with the wildcard ``<*>``.
2. **Fixed-depth parse tree** -- masked lines are routed to a leaf by
   (token count, log level, service name), so only clusters in the same
   leaf are ever compared.
3. **Similarity clustering** -- a line joins the most similar cluster in its
   leaf when token similarity is at least ``sim_threshold``; positions that
   disagree become wildcards in the cluster template.  Otherwise a new
   cluster (template) is created.

At inference time :meth:`DrainMiner.match` returns the best cluster id, or
``-1`` when nothing in the leaf is similar enough -- that "never seen this
template before" signal is one of the anomaly detector's strongest features.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

WILDCARD = "<*>"

# Order matters: specific patterns first, bare numbers last.
_MASK_RULES: list[tuple[re.Pattern, str]] = [
    # ISO timestamp at line start
    (re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"), WILDCARD),
    # trace / correlation ids
    (re.compile(r"trace=[0-9a-f]+"), f"trace={WILDCARD}"),
    # numeric measurements appended to every line
    (re.compile(r"latency_ms=\d+"), f"latency_ms={WILDCARD}"),
    (re.compile(r"bytes=\d+"), f"bytes={WILDCARD}"),
    # key=value parameters whose value is an identifier / category code
    (re.compile(r"\b(user|order|session|host|method|path|region|device|"
                r"carrier|warehouse|sku|channel|provider|supplier|template|"
                r"component|key|shard|status)=[^\s]+"), r"\1=" + WILDCARD),
    # IPv4 addresses
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), WILDCARD),
    # UUIDs
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
     WILDCARD),
    # long hex identifiers (session ids, gateway references, ...)
    (re.compile(r"\b[0-9a-f]{12,}\b"), WILDCARD),
    # ids glued to a prefix, e.g. u4821, ord-918273, sku-1234
    (re.compile(r"\b[a-z]+-\d+\b"), WILDCARD),
    # any remaining bare number (int or float)
    (re.compile(r"\b\d+(?:\.\d+)?\b"), WILDCARD),
]

_TRACE_RE = re.compile(r"trace=([0-9a-f]+)")
_LATENCY_RE = re.compile(r"latency_ms=(\d+)")
_BYTES_RE = re.compile(r"bytes=(\d+)")


def mask_line(line: str) -> str:
    """Replace variable substrings of a raw log line with ``<*>``."""
    masked = line
    for pattern, replacement in _MASK_RULES:
        masked = pattern.sub(replacement, masked)
    return masked


def tokenise(line: str) -> list[str]:
    """Mask a line and split it into tokens."""
    return mask_line(line).split()


def parse_trace_id(line: str) -> str:
    """Extract the trace/session id, or '' when absent."""
    match = _TRACE_RE.search(line)
    return match.group(1) if match else ""


def parse_numeric_params(line: str) -> tuple[float, float]:
    """Extract (latency_ms, bytes) numeric parameters from a raw line."""
    latency = _LATENCY_RE.search(line)
    size = _BYTES_RE.search(line)
    return (float(latency.group(1)) if latency else 0.0,
            float(size.group(1)) if size else 0.0)


@dataclass
class Cluster:
    """One mined template."""

    cluster_id: int
    template_tokens: list[str]
    count: int = 0

    @property
    def template(self) -> str:
        return " ".join(self.template_tokens)


def _similarity(template_tokens: list[str], tokens: list[str]) -> float:
    """Fraction of positions that match (wildcards match anything)."""
    if len(template_tokens) != len(tokens):
        return 0.0
    matches = sum(1 for a, b in zip(template_tokens, tokens)
                  if a == WILDCARD or a == b)
    return matches / len(tokens)


@dataclass
class DrainMiner:
    """Online Drain template miner.

    Parameters
    ----------
    sim_threshold:
        Minimum token similarity for a line to join an existing cluster
        (and, at inference time, to be considered a known template).
    """

    sim_threshold: float = 0.75
    clusters: list[Cluster] = field(default_factory=list)
    _leaves: dict[tuple, list[int]] = field(default_factory=dict)

    # -- parse-tree routing -------------------------------------------------
    @staticmethod
    def _leaf_key(tokens: list[str]) -> tuple:
        # Fixed-depth tree: token count -> level -> service.
        level = tokens[1] if len(tokens) > 1 else ""
        service = tokens[2] if len(tokens) > 2 else ""
        return (len(tokens), level, service)

    def _best_cluster(self, tokens: list[str]) -> tuple[int, float]:
        """Most similar cluster id in the leaf and its similarity."""
        best_id, best_sim = -1, 0.0
        for cid in self._leaves.get(self._leaf_key(tokens), []):
            sim = _similarity(self.clusters[cid].template_tokens, tokens)
            if sim > best_sim:
                best_id, best_sim = cid, sim
        return best_id, best_sim

    # -- training (online) --------------------------------------------------
    def add_line(self, line: str) -> int:
        """Feed one line to the miner; returns its cluster id."""
        tokens = tokenise(line)
        cid, sim = self._best_cluster(tokens)
        if cid >= 0 and sim >= self.sim_threshold:
            cluster = self.clusters[cid]
            # Generalise: positions that disagree become wildcards.
            cluster.template_tokens = [
                a if a == b else WILDCARD
                for a, b in zip(cluster.template_tokens, tokens)
            ]
            cluster.count += 1
            return cid
        cid = len(self.clusters)
        self.clusters.append(Cluster(cid, list(tokens), count=1))
        self._leaves.setdefault(self._leaf_key(tokens), []).append(cid)
        return cid

    def fit(self, lines) -> list[int]:
        """Mine templates from an iterable of lines; returns cluster ids."""
        return [self.add_line(line) for line in lines]

    # -- inference ----------------------------------------------------------
    def match(self, line: str) -> int:
        """Cluster id for a new line, or -1 if the template is unseen."""
        tokens = tokenise(line)
        cid, sim = self._best_cluster(tokens)
        return cid if sim >= self.sim_threshold else -1

    def match_many(self, lines) -> list[int]:
        return [self.match(line) for line in lines]

    @property
    def n_templates(self) -> int:
        return len(self.clusters)

    def templates(self) -> list[str]:
        return [c.template for c in self.clusters]

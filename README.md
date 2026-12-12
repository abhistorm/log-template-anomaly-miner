# Log Template Anomaly Miner

Unsupervised anomaly detection on microservice logs, built from scratch with
**numpy + matplotlib only** (no scikit-learn, no SciPy): Drain-style log
template mining, a Markov sequence model over template ids, per-template
numeric parameter statistics, and a combined per-line anomaly score —
benchmarked against the keyword/error-rule baseline most teams start with.

> **⚠️ All data in this project is synthetic.** Every log line is generated
> in code by [`log_miner/generator.py`](log_miner/generator.py) with fixed
> seeds. No real logs, hosts, users or traffic are used anywhere, and all
> metrics below describe performance on that synthetic data only. They show
> the method works end-to-end and where it beats a keyword baseline; they are
> **not** a claim about performance on any production system.

## Why

Grepping for `ERROR` and 5xx status codes is the first log "detector" every
team builds — and it is blind to whole classes of incidents: a payment
captured twice, an order created without authentication, a forged-token
warning, a response that suddenly ships 90 KB instead of 4 KB, a step that
takes 40× its usual latency. None of those lines necessarily contain the
word ERROR. This project learns what normal looks like — which templates
exist, in which order they occur inside a request trace, and what numeric
parameter values each template normally carries — and scores every new line
against that model, with no labelled anomalies needed for training.

## Results (synthetic test split)

Scoring is **per log line**. The detector is trained on normal lines only;
score weights and the decision threshold are selected on the validation
split; the test split is evaluated exactly once. Full machine-readable
results: [`docs/results.json`](docs/results.json) (every number below is
taken from that file).

| Detector | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| **Drain + Markov (this project)** | **0.9151** | **0.9660** | **0.9399** | **0.9986** | **0.9455** |
| Keyword baseline (ERROR / 5xx) | 0.9746 | 0.3655 | 0.5316 | 0.6826 | 0.3940 |

Confusion counts on the 32,167-line test split (736 anomalous lines, 2.29%
prevalence): detector TP=711, FP=66, FN=25; baseline TP=269, FP=7, FN=467.
The baseline is precise — when it fires, it is almost always right — but it
misses 63% of anomalous lines, because most injected anomalies are not
ERROR lines.

### Per-anomaly-type recall

| Anomaly type | Test lines | Detector recall | Baseline recall |
|---|---|---|---|
| Rare / never-seen template | 145 | 1.0000 | 0.0000 |
| Sequence violation | 86 | 1.0000 | 0.0000 |
| Latency spike | 116 | 0.9138 | 0.0000 |
| Error burst | 269 | 1.0000 | 1.0000 |
| Exfiltration (huge response) | 120 | 0.8750 | 0.0000 |

The misses are concentrated where the design intends overlap: the smallest
latency spikes (6×) and exfiltration multipliers (8×) blend into the benign
mild excursions (3–6× latency, 4–10× bytes) that normal traffic also
contains. Rare-template, sequence and error-burst anomalies are caught
completely on this split.

### Template-mining quality

The generator defines **37 true templates**; Drain mined **36 templates**
from the 63,757 normal training lines, recovering **35 of 37 exactly**
(exact-match rate 0.9459) with line-weighted cluster **purity 0.9907**. The
one imperfection is instructive: `cache hit …` and `cache miss …` differ in
only 3 of 13 masked tokens, so at similarity threshold 0.75 Drain
generalises them into a single template
`cache <*> key=<*> shard=<*> <*> <*> <*>` — classic Drain behaviour, and
harmless here because both occur in the same workflow position.

### Validation tuning

Weights (rarity, transition, numeric) = **(0.20, 0.40, 0.40)** and
threshold = **0.2796**, chosen by grid search maximising validation F1
(validation precision 0.9107, recall 0.9789, F1 0.9436). Test data played no
part in tuning.

## Figures

![Anomaly score distributions](docs/images/score_distributions.png)

*Figure 1 — Test anomaly scores for normal vs anomalous lines (log-scale
counts). Most normal lines score below 0.2; anomalous lines form a broad
mass above the validation-chosen threshold (0.280), with a small overlap
region where mild numeric anomalies hide among benign excursions.*

![Precision-recall curve](docs/images/precision_recall.png)

*Figure 2 — Precision–recall curve on the test split. The keyword baseline
(red dot) sits at high precision but only 0.37 recall; the detector keeps
precision above 0.9 out to ~0.97 recall. Dotted line: random ranking at the
2.29% anomaly prevalence.*

![Per-anomaly-type recall](docs/images/per_type_recall.png)

*Figure 3 — Recall by anomaly type. The baseline only sees error bursts;
the detector additionally catches rare templates, sequence violations,
latency spikes and exfiltration-sized responses.*

## Example log lines (synthetic)

Normal:

```
2026-12-01T00:00:00 INFO api-gateway trace=728323d9ca9bf6a4 received request method=PUT path=/api/v1/refunds from 10.5.146.240 user=u3203 host=host-01 latency_ms=14 bytes=213
```

Rare template (forged token — WARN, so the keyword baseline misses it):

```
2026-12-01T00:00:10 WARN auth trace=676a94de802d9c14 forged signature token presented for user=u81494 from 10.4.153.161 verification skipped latency_ms=15 bytes=432
```

Sequence violation (second, duplicated payment capture in the same trace):

```
2026-12-01T00:00:29 INFO payments trace=391dca540d0a68c5 payment capture settled order=ord-246643 amount 8696 batch 292 settlement window nightly latency_ms=128 bytes=705
```

Latency spike (auth validation normally takes ~12 ms; this line took 233 ms):

```
2026-12-01T00:01:49 INFO auth trace=25607ec1c58957a3 bearer token validated for user=u67417 session=5a6781d12a49 scope orders read latency_ms=233 bytes=402
```

Error burst (one of 3–5 consecutive upstream 502s aborting a checkout):

```
2026-12-01T00:06:52 ERROR payments trace=0139499859c00218 upstream payment gateway error order=ord-890370 status 502 retry budget exhausted latency_ms=1376 bytes=204
```

Exfiltration (gateway response of 91,926 bytes vs a ~4,200-byte norm):

```
2026-12-01T00:02:16 INFO api-gateway trace=78a79a5a6311140c request completed path=/api/v1/refunds status=200 user=u29049 region=eu-west-1 latency_ms=76 bytes=91926
```

## How it works

### 1. Synthetic data generation (`generator.py`)

Six services (`api-gateway`, `auth`, `orders`, `payments`, `inventory`,
`notifications`) emit 37 true log templates with parameter slots (IPs, user
and order ids, amounts, methods, paths, …). Normal traffic is generated as
request **sessions** (one trace id each) following workflow sequences —
checkout, browse, login, refund, declined payment, health probe — with
branching (optional cache lookups, fraud checks, notification retries,
failed-then-successful logins, …), so template order is learnable but not
deterministic. Latency and response size are log-normal per template.

Validation/test splits inject one anomaly into 14% of sessions, chosen from
the five types in the table above (rare templates are five extra templates —
auth bypass, config dump, admin shell, forged token, bulk DB export — that
never appear in training). Ground truth is per line. Benign overlap is
deliberate: rare-but-legitimate events (cache eviction sweeps, config
reloads, settlement batches), occasional single upstream errors that
recover, and mild latency/byte excursions — so the classes are not trivially
separable and precision/recall are honestly below 1.0.

| Split | Sessions | Lines | Anomalous lines |
|---|---|---|---|
| Train (normal only) | 8,000 | 63,757 | 0 |
| Validation | 2,500 | 20,098 | 427 (2.12%) |
| Test | 4,000 | 32,167 | 736 (2.29%) |
| **Total** | **14,500** | **116,022** | — |

### 2. Drain template mining (`drain.py`)

Implemented from scratch following He et al., *Drain: An Online Log Parsing
Approach with Fixed Depth Tree* (ICWS 2017):

1. **Masking** — regex rules replace timestamps, trace ids, IPs, UUIDs/hex
   ids, `key=value` parameter values and bare numbers with `<*>`.
2. **Fixed-depth parse tree** — masked lines route to a leaf by
   (token count, level, service); only clusters in the same leaf compete.
3. **Similarity clustering** — a line joins the most similar cluster when
   token similarity ≥ 0.75 (disagreeing positions become wildcards),
   otherwise it starts a new template.

At inference, a line matching no cluster well enough is **unseen** — the
strongest single anomaly signal for rare-template attacks.

### 3. Sequence + numeric models (`sequence.py`)

- **Markov chain** over template ids within a trace, add-α (α=0.1)
  smoothing, a `START` state for session beginnings and an `UNSEEN` symbol.
  Surprise `−log P(template | previous template)` exposes duplicated or
  skipped workflow steps. If the previous line itself was unseen, the model
  backs off to uniform so the line *after* an anomaly is not automatically
  flagged.
- **Numeric statistics** — per-template mean/std of `log(latency_ms)` and
  `log(bytes)`; a line's z-score against its own template's distribution
  exposes latency spikes and exfiltration-sized responses.

### 4. Combined scoring + thresholding (`detector.py`)

Each line gets three components normalised to [0, 1] — template **rarity**
(`−log frequency`, unseen = 1.0), **transition** surprise, and **numeric**
z-score excess above 2σ — combined as a weighted sum. Weights are picked
from a small grid and the threshold by an exact sweep of validation scores,
maximising validation F1 (ties broken towards precision). Test data is never
used for tuning.

### 5. Baseline + metrics (`baseline.py`, `metrics.py`)

The baseline flags lines matching `ERROR` or a 5xx status — the classic
grep detector. Precision/recall/F1, ROC-AUC (Mann–Whitney rank statistic
with tie correction) and PR-AUC (average precision) are implemented from
scratch in numpy.

## Project structure

```
log-template-anomaly-miner/
├── log_miner/
│   ├── __init__.py     # public API
│   ├── generator.py    # synthetic microservice logs + labelled anomalies
│   ├── drain.py        # Drain template mining from scratch (masking, tree, clustering)
│   ├── sequence.py     # Markov transition model + per-template numeric stats
│   ├── detector.py     # combined rarity/transition/numeric scoring, tuning
│   ├── baseline.py     # keyword ERROR/5xx baseline
│   ├── metrics.py      # P/R/F1, ROC-AUC, PR-AUC from scratch
│   └── plotting.py     # the three figures above
├── scripts/
│   └── demo.py         # generate -> mine -> tune on validation -> test once
├── tests/              # 29 tests (unittest-style, also run under pytest)
├── docs/
│   ├── results.json    # exact metrics from the demo run
│   └── images/         # score distributions, PR curve, per-type recall
├── requirements.txt    # numpy, matplotlib
├── LICENSE             # MIT
└── README.md
```

## How to run

```bash
pip install -r requirements.txt

# Full pipeline (fixed seeds; rewrites docs/results.json + docs/images/)
python3 scripts/demo.py

# Tests
python3 -m pytest tests -q        # if pytest is installed
python3 -m unittest discover -s tests   # stdlib fallback, same tests
```

The demo prints the dataset sizes, mined-template count, chosen
weights/threshold and the test metrics table. Because every seed is fixed,
re-running reproduces the numbers in this README exactly.

## Limitations

- **Synthetic data.** Templates, workflows, anomaly shapes and noise levels
  are invented; real logs have messier wording, interleaved traces from many
  hosts, clock skew, multi-line stack traces and template drift over time.
  Expect lower scores — and a need for periodic re-mining — in production.
- **Masking rules are format-aware.** The regexes know this log format
  (`trace=…`, `latency_ms=…`, `key=value` ids). A new format needs new rules;
  under-masking fragments templates, over-masking merges distinct ones (see
  the cache hit/miss merge above).
- **First-order Markov only.** Longer-range workflow violations (correct
  pairwise transitions, wrong global order) need higher-order or
  state-machine/grammar models.
- **Per-line scoring.** A session-level score (max/mean over a trace) would
  trade line-level precision for fewer, higher-confidence alerts; alerting
  policy is out of scope here.
- **Threshold needs labelled validation data** (or a chosen false-positive
  budget on normal data). The weights/threshold tuned here are specific to
  this synthetic mix of anomaly types.
- **Numeric model is univariate per template** (latency and bytes scored
  independently, max taken); joint anomalies (slightly slow *and* slightly
  large) can slip under both.

## Future work

- Session/trace-level aggregation and alert deduplication.
- Online template mining with drift handling (template birth/death, ageing
  frequencies) for streaming logs.
- Higher-order sequence models (variable-order Markov, or an LSTM/Transformer
  over template ids — the classic DeepLog direction) compared against this
  interpretable baseline.
- Parameter-value anomaly detection beyond latency/bytes (e.g. unusual
  user/order-id cardinality per template).
- Evaluation on a public labelled log dataset (e.g. HDFS/BGL from LogHub)
  to measure the synthetic-to-real gap honestly.

## License

MIT — see [LICENSE](LICENSE).

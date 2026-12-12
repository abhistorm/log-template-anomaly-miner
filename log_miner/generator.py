"""Synthetic microservice log generation.

ALL DATA IN THIS PROJECT IS SYNTHETIC.  No real log file, host, user or
traffic is used anywhere.  This module invents a small e-commerce platform
made of six services, defines the true log templates those services emit,
generates normal request "sessions" (one trace id per session) that follow
realistic workflow sequences, and -- for validation/test splits -- injects
labelled anomalies of five types:

1. ``rare_template``      a never-seen-in-training template (auth bypass,
                          config dump, admin shell, forged token, bulk
                          database export);
2. ``sequence_violation`` a duplicated step (double inventory reservation,
                          double payment capture, ...) or a skipped step
                          (order created with no preceding auth validation);
3. ``latency_spike``      a normal template whose latency parameter is
                          multiplied by 6x-60x;
4. ``error_burst``        3-5 consecutive upstream-gateway ERROR lines that
                          abort a checkout;
5. ``exfiltration``       a normal response line whose byte count is
                          multiplied by 8x-200x.

Ground truth is **per line**: every generated record carries ``label``
(1 = anomalous line) and ``anomaly_type``.  Benign overlap is deliberately
included so the task is not trivially separable: rare-but-legitimate events
(cache eviction sweeps, config reloads, settlement batches), occasional
single upstream errors that recover, mild benign latency/byte excursions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

SERVICES = (
    "api-gateway",
    "auth",
    "orders",
    "payments",
    "inventory",
    "notifications",
)

ANOMALY_TYPES = (
    "rare_template",
    "sequence_violation",
    "latency_spike",
    "error_burst",
    "exfiltration",
)

# Relative frequency of each anomaly type among anomalous sessions.
# Error bursts are rarer per session but contribute several lines each.
_ANOMALY_WEIGHTS = np.array([0.22, 0.22, 0.22, 0.12, 0.22])
_ANOMALY_WEIGHTS = _ANOMALY_WEIGHTS / _ANOMALY_WEIGHTS.sum()


@dataclass(frozen=True)
class Template:
    """One true log template: fixed wording plus ``{slot}`` parameters."""

    tid: str
    service: str
    level: str
    pattern: str
    latency_ms: float  # median latency
    bytes_: float  # median response size
    status: int = 200


def _t(tid, service, level, pattern, latency, size, status=200):
    return Template(tid, service, level, pattern, latency, size, status)


# ---------------------------------------------------------------------------
# The 36 true templates emitted by normal traffic.
# ---------------------------------------------------------------------------
_TEMPLATES = [
    # api-gateway -----------------------------------------------------------
    _t("gw_received", "api-gateway", "INFO",
       "received request method={method} path={path} from {ip} user={user} host={host}",
       8, 420),
    _t("gw_completed", "api-gateway", "INFO",
       "request completed path={path} status={status} user={user} region={region}",
       45, 4200),
    _t("gw_health", "api-gateway", "INFO",
       "health probe ok component={component} host={host}", 3, 180),
    _t("gw_rate_limited", "api-gateway", "WARN",
       "rate limit exceeded for client {ip} quota {quota} window seconds {window}",
       5, 260, status=429),
    _t("gw_cache_hit", "api-gateway", "INFO",
       "cache hit key={cachekey} shard={shard} ttl seconds {ttl}", 2, 900),
    _t("gw_cache_miss", "api-gateway", "INFO",
       "cache miss key={cachekey} shard={shard} backend fetch scheduled", 6, 240),
    _t("gw_cache_evicted", "api-gateway", "INFO",
       "cache eviction sweep removed entries count {count} shard={shard} reason memory pressure",
       30, 320),
    _t("gw_config_reloaded", "api-gateway", "INFO",
       "configuration reloaded version {version} source config service host={host}",
       55, 380),
    # auth ------------------------------------------------------------------
    _t("auth_login_attempt", "auth", "INFO",
       "login attempt started for user={user} from {ip} device={device}", 18, 340),
    _t("auth_token_issued", "auth", "INFO",
       "access token issued for user={user} session={session} expires minutes {expiry}",
       26, 620),
    _t("auth_login_failed", "auth", "WARN",
       "login failed for user={user} from {ip} reason invalid credentials attempts {attempts}",
       22, 300, status=401),
    _t("auth_validated", "auth", "INFO",
       "bearer token validated for user={user} session={session} scope orders read",
       12, 380),
    _t("auth_token_refreshed", "auth", "INFO",
       "refresh token rotated for user={user} session={session} generation {generation}",
       20, 540),
    _t("auth_logout", "auth", "INFO",
       "user signed out user={user} session={session} device={device}", 10, 260),
    # orders ----------------------------------------------------------------
    _t("order_created", "orders", "INFO",
       "order created order={order} user={user} items {items} total amount {amount} currency INR",
       64, 1100),
    _t("order_cancelled", "orders", "INFO",
       "order cancelled order={order} reason payment declined refund not required",
       38, 520),
    _t("order_listed", "orders", "INFO",
       "order history listed for user={user} page {page} results {results}",
       52, 8500),
    _t("order_status_queried", "orders", "INFO",
       "order status queried order={order} state shipped carrier={carrier}",
       34, 980),
    _t("order_shipped", "orders", "INFO",
       "order dispatched order={order} warehouse={warehouse} carrier={carrier} parcels {parcels}",
       72, 760),
    # payments --------------------------------------------------------------
    _t("pay_fraud_check", "payments", "INFO",
       "fraud screening passed order={order} risk score {risk} model version {version}",
       88, 460),
    _t("pay_authorised", "payments", "INFO",
       "payment authorisation approved order={order} amount {amount} method={method} gateway ref {ref}",
       210, 640),
    _t("pay_captured", "payments", "INFO",
       "payment capture settled order={order} amount {amount} batch {batch} settlement window nightly",
       165, 580),
    _t("pay_declined", "payments", "WARN",
       "payment declined order={order} amount {amount} issuer code {code} method={method}",
       190, 520, status=402),
    _t("pay_refund_initiated", "payments", "INFO",
       "refund initiated order={order} amount {amount} destination original instrument",
       120, 560),
    _t("pay_refund_completed", "payments", "INFO",
       "refund completed order={order} amount {amount} bank reference {ref} eta days {eta}",
       140, 600),
    _t("pay_upstream_error", "payments", "ERROR",
       "upstream payment gateway error order={order} status {status} retry budget exhausted",
       950, 340, status=502),
    _t("pay_settlement_batch", "payments", "INFO",
       "settlement batch reconciled batch {batch} transactions {count} total amount {amount}",
       480, 720),
    # inventory -------------------------------------------------------------
    _t("inv_checked", "inventory", "INFO",
       "stock availability checked sku={sku} warehouse={warehouse} available units {units}",
       28, 700),
    _t("inv_reserved", "inventory", "INFO",
       "inventory reserved order={order} sku={sku} quantity {qty} warehouse={warehouse}",
       44, 560),
    _t("inv_committed", "inventory", "INFO",
       "inventory committed order={order} sku={sku} quantity {qty} bin location {bin}",
       40, 540),
    _t("inv_released", "inventory", "INFO",
       "inventory reservation released order={order} sku={sku} quantity {qty} reason cancelled",
       36, 500),
    _t("inv_low_stock", "inventory", "WARN",
       "low stock warning sku={sku} warehouse={warehouse} remaining units {units} reorder point {reorder}",
       16, 430),
    _t("inv_restocked", "inventory", "INFO",
       "stock replenished sku={sku} warehouse={warehouse} received units {units} supplier={supplier}",
       58, 610),
    # notifications ---------------------------------------------------------
    _t("notif_rendered", "notifications", "INFO",
       "notification content rendered template={notif_template} locale en-IN variables {count}",
       24, 480),
    _t("notif_queued", "notifications", "INFO",
       "notification queued user={user} channel={channel} template={notif_template} priority normal",
       30, 440),
    _t("notif_sent", "notifications", "INFO",
       "notification delivered user={user} channel={channel} provider={provider} message ref {ref}",
       96, 620),
    _t("notif_failed", "notifications", "WARN",
       "notification delivery failed user={user} channel={channel} provider={provider} will retry",
       110, 460),
]

TEMPLATES: dict[str, Template] = {t.tid: t for t in _TEMPLATES}

# Templates that ONLY appear as injected anomalies -- never in training data.
_RARE_TEMPLATES = [
    _t("auth_bypass", "auth", "WARN",
       "authentication bypass token accepted for admin user={user} source {ip} policy override enabled",
       15, 700),
    _t("config_dump", "api-gateway", "INFO",
       "full configuration dump exported by operator user={user} secrets redacted false",
       320, 48000),
    _t("admin_shell", "api-gateway", "WARN",
       "interactive admin shell opened on host={host} by user={user} privilege escalated",
       40, 900),
    _t("token_forged", "auth", "WARN",
       "forged signature token presented for user={user} from {ip} verification skipped",
       14, 520),
    _t("db_export", "orders", "INFO",
       "bulk database export started table customers rows {rows} destination external bucket",
       640, 26000),
]
RARE_TEMPLATES: dict[str, Template] = {t.tid: t for t in _RARE_TEMPLATES}
ALL_TEMPLATES: dict[str, Template] = {**TEMPLATES, **RARE_TEMPLATES}


@dataclass
class LogRecord:
    """One generated log line plus its ground-truth annotation."""

    line: str
    session_id: int
    trace_id: str
    true_template: str
    label: int = 0  # 1 = anomalous line
    anomaly_type: str | None = None
    latency_ms: int = 0
    bytes_: int = 0


@dataclass
class _Event:
    """A not-yet-rendered log event inside a session."""

    tid: str
    label: int = 0
    anomaly_type: str | None = None
    latency_mult: float = 1.0
    bytes_mult: float = 1.0


# ---------------------------------------------------------------------------
# Slot filling
# ---------------------------------------------------------------------------
_PATHS = ["/api/v1/orders", "/api/v1/checkout", "/api/v1/profile",
          "/api/v1/catalog", "/api/v1/refunds", "/api/v1/login"]
_METHODS = ["GET", "POST", "PUT", "DELETE"]
_REGIONS = ["ap-south-1", "ap-south-2", "eu-west-1"]
_DEVICES = ["android", "ios", "web-chrome", "web-safari"]
_CARRIERS = ["delhivery", "bluedart", "ekart"]
_WAREHOUSES = ["wh-mumbai-1", "wh-delhi-2", "wh-blr-1"]
_CHANNELS = ["email", "sms", "push"]
_PROVIDERS = ["ses", "twilio", "fcm"]
_NOTIF_TEMPLATES = ["order-confirmed", "refund-done", "otp-code", "shipped"]
_COMPONENTS = ["database", "cache", "queue", "search"]
_SUPPLIERS = ["supplier-a", "supplier-b", "supplier-c"]
_PAY_METHODS = ["card", "upi", "netbanking", "wallet"]


def _slots(rng: np.random.Generator, template: Template, shared: dict) -> dict:
    """Random parameter values for one event (user/order shared per session)."""
    return {
        "ip": f"10.{rng.integers(0, 8)}.{rng.integers(0, 256)}.{rng.integers(1, 255)}",
        "user": shared["user"],
        "order": shared["order"],
        "session": shared["session"],
        "host": f"host-{rng.integers(1, 24):02d}",
        "method": _PAY_METHODS[rng.integers(len(_PAY_METHODS))]
        if template.service == "payments" else _METHODS[rng.integers(len(_METHODS))],
        "path": _PATHS[rng.integers(len(_PATHS))],
        "region": _REGIONS[rng.integers(len(_REGIONS))],
        "device": _DEVICES[rng.integers(len(_DEVICES))],
        "carrier": _CARRIERS[rng.integers(len(_CARRIERS))],
        "warehouse": _WAREHOUSES[rng.integers(len(_WAREHOUSES))],
        "channel": _CHANNELS[rng.integers(len(_CHANNELS))],
        "provider": _PROVIDERS[rng.integers(len(_PROVIDERS))],
        "notif_template": _NOTIF_TEMPLATES[rng.integers(len(_NOTIF_TEMPLATES))],
        "component": _COMPONENTS[rng.integers(len(_COMPONENTS))],
        "supplier": _SUPPLIERS[rng.integers(len(_SUPPLIERS))],
        "sku": f"sku-{rng.integers(1000, 9999)}",
        "cachekey": f"ck-{rng.integers(10000, 99999)}",
        "shard": f"shard-{rng.integers(0, 16)}",
        "amount": int(rng.integers(199, 49999)),
        "items": int(rng.integers(1, 7)),
        "qty": int(rng.integers(1, 5)),
        "units": int(rng.integers(0, 900)),
        "count": int(rng.integers(2, 4000)),
        "rows": int(rng.integers(50000, 900000)),
        "page": int(rng.integers(1, 12)),
        "results": int(rng.integers(0, 50)),
        "parcels": int(rng.integers(1, 4)),
        "ttl": int(rng.integers(30, 3600)),
        "quota": int(rng.choice([100, 300, 1000])),
        "window": int(rng.choice([60, 300])),
        "version": int(rng.integers(3, 40)),
        "expiry": int(rng.choice([15, 30, 60])),
        "attempts": int(rng.integers(1, 6)),
        "generation": int(rng.integers(1, 30)),
        "risk": round(float(rng.uniform(0.01, 0.6)), 3),
        "ref": f"{int(rng.integers(0, 2**48)):012x}",
        "batch": int(rng.integers(100, 999)),
        "code": int(rng.choice([51, 54, 57, 91])),
        "eta": int(rng.integers(2, 8)),
        "bin": int(rng.integers(1, 400)),
        "reorder": int(rng.choice([10, 25, 50])),
        "status": template.status,
    }


# ---------------------------------------------------------------------------
# Normal workflow sessions
# ---------------------------------------------------------------------------
def _maybe(rng, p, tid):
    return [_Event(tid)] if rng.random() < p else []


def _normal_session(rng: np.random.Generator) -> list[_Event]:
    """One normal session following a workflow, with branching."""
    kind = rng.choice(
        ["checkout", "browse", "login", "refund", "declined", "health"],
        p=[0.44, 0.20, 0.12, 0.08, 0.07, 0.09],
    )
    if kind == "health":
        return [_Event("gw_health")]
    events = [_Event("gw_received")]
    if kind == "login":
        events += [_Event("auth_login_attempt")]
        if rng.random() < 0.18:  # one failed attempt, then success
            events += [_Event("auth_login_failed"), _Event("auth_login_attempt")]
        events += [_Event("auth_token_issued")]
        events += _maybe(rng, 0.15, "auth_logout")
        events += [_Event("gw_completed")]
        return events

    events += [_Event("auth_validated")]
    # Optional cache behaviour after auth.
    r = rng.random()
    if r < 0.16:
        events += [_Event("gw_cache_hit")]
    elif r < 0.26:
        events += [_Event("gw_cache_miss")]

    if kind == "browse":
        events += _maybe(rng, 0.20, "auth_token_refreshed")
        events += [_Event("inv_checked")]
        events += _maybe(rng, 0.10, "inv_low_stock")
        events += _maybe(rng, 0.06, "inv_restocked")
        events += _maybe(rng, 0.35, "order_listed")
        events += _maybe(rng, 0.25, "order_status_queried")
        events += _maybe(rng, 0.05, "gw_rate_limited")
        events += [_Event("gw_completed")]
        return events

    if kind == "refund":
        events += [_Event("pay_refund_initiated"), _Event("pay_refund_completed")]
        events += _notify(rng)
        events += [_Event("gw_completed")]
        return events

    # checkout / declined share the front half
    events += [_Event("order_created")]
    events += _maybe(rng, 0.30, "inv_checked")
    events += [_Event("inv_reserved")]
    if kind == "declined":
        events += [_Event("pay_declined"), _Event("order_cancelled"),
                   _Event("inv_released"), _Event("gw_completed")]
        return events

    events += _maybe(rng, 0.30, "pay_fraud_check")
    if rng.random() < 0.006:
        # Benign single upstream error: usually recovers, sometimes aborts.
        events += [_Event("pay_upstream_error")]
        if rng.random() < 0.5:
            events += [_Event("gw_completed")]
            return events
    events += [_Event("pay_authorised"), _Event("pay_captured"),
               _Event("inv_committed")]
    events += _maybe(rng, 0.18, "order_shipped")
    events += _notify(rng)
    events += [_Event("gw_completed")]
    return events


def _notify(rng) -> list[_Event]:
    events = _maybe(rng, 0.40, "notif_rendered")
    events += [_Event("notif_queued")]
    if rng.random() < 0.07:  # delivery fails once, then succeeds
        events += [_Event("notif_failed")]
    events += [_Event("notif_sent")]
    return events


_BENIGN_RARE = ["gw_cache_evicted", "gw_config_reloaded", "pay_settlement_batch"]


def _add_benign_noise(rng, events: list[_Event]) -> list[_Event]:
    """Rare-but-legitimate events and mild numeric excursions (unlabelled)."""
    if rng.random() < 0.0045 and len(events) > 2:
        pos = int(rng.integers(1, len(events)))
        events.insert(pos, _Event(_BENIGN_RARE[rng.integers(len(_BENIGN_RARE))]))
    for ev in events:
        if rng.random() < 0.005:  # mild benign latency excursion, 3x-6x
            ev.latency_mult = float(rng.uniform(3.0, 6.0))
        if rng.random() < 0.003:  # benign large response, 4x-10x bytes
            ev.bytes_mult = float(rng.uniform(4.0, 10.0))
    return events


# ---------------------------------------------------------------------------
# Anomaly injection
# ---------------------------------------------------------------------------
def _inject(rng, events: list[_Event], anomaly_type: str) -> list[_Event]:
    if anomaly_type == "rare_template":
        tid = list(RARE_TEMPLATES)[rng.integers(len(RARE_TEMPLATES))]
        pos = int(rng.integers(0, len(events) + 1))
        events.insert(pos, _Event(tid, label=1, anomaly_type=anomaly_type))

    elif anomaly_type == "sequence_violation":
        duplicable = [i for i, e in enumerate(events)
                      if e.tid in ("inv_reserved", "pay_captured",
                                   "auth_validated", "notif_sent")]
        skippable = [i for i, e in enumerate(events)
                     if e.tid in ("auth_validated", "pay_authorised")
                     and i + 1 < len(events)]
        if duplicable and (rng.random() < 0.6 or not skippable):
            i = duplicable[rng.integers(len(duplicable))]
            events.insert(i + 1, _Event(events[i].tid, label=1,
                                        anomaly_type=anomaly_type))
        elif skippable:
            i = skippable[rng.integers(len(skippable))]
            del events[i]  # skipped step: the next line is the violation
            events[i].label = 1
            events[i].anomaly_type = anomaly_type
        else:  # fall back to a rare template so the session stays anomalous
            return _inject(rng, events, "rare_template")

    elif anomaly_type == "latency_spike":
        i = int(rng.integers(len(events)))
        events[i].latency_mult = float(math.exp(rng.uniform(math.log(6), math.log(60))))
        events[i].label = 1
        events[i].anomaly_type = anomaly_type

    elif anomaly_type == "error_burst":
        # Modelled as an aborted checkout: burst of upstream ERROR lines
        # after inventory reservation, then the gateway completes (failed).
        burst = [_Event("pay_upstream_error", label=1, anomaly_type=anomaly_type)
                 for _ in range(int(rng.integers(3, 6)))]
        events = [_Event("gw_received"), _Event("auth_validated"),
                  _Event("order_created"), _Event("inv_reserved"),
                  *burst, _Event("gw_completed")]

    elif anomaly_type == "exfiltration":
        candidates = [i for i, e in enumerate(events)
                      if e.tid in ("gw_completed", "notif_sent", "order_listed")]
        i = candidates[rng.integers(len(candidates))] if candidates \
            else len(events) - 1
        events[i].bytes_mult = float(math.exp(rng.uniform(math.log(8), math.log(200))))
        events[i].label = 1
        events[i].anomaly_type = anomaly_type

    return events


# ---------------------------------------------------------------------------
# Rendering + dataset generation
# ---------------------------------------------------------------------------
def _render(rng, events, session_id, clock):
    shared = {
        "user": f"u{rng.integers(1000, 99999)}",
        "order": f"ord-{rng.integers(100000, 999999)}",
        "session": f"{int(rng.integers(0, 2**48)):012x}",
    }
    trace_id = f"{int(rng.integers(0, 2**63)):016x}"
    records = []
    for ev in events:
        template = ALL_TEMPLATES[ev.tid]
        clock += timedelta(seconds=float(rng.uniform(0.01, 1.5)))
        latency = max(1, int(round(
            template.latency_ms * math.exp(rng.normal(0, 0.35)) * ev.latency_mult)))
        size = max(40, int(round(
            template.bytes_ * math.exp(rng.normal(0, 0.45)) * ev.bytes_mult)))
        message = template.pattern.format(**_slots(rng, template, shared))
        line = (f"{clock:%Y-%m-%dT%H:%M:%S} {template.level} {template.service} "
                f"trace={trace_id} {message} latency_ms={latency} bytes={size}")
        records.append(LogRecord(line=line, session_id=session_id,
                                 trace_id=trace_id, true_template=ev.tid,
                                 label=ev.label, anomaly_type=ev.anomaly_type,
                                 latency_ms=latency, bytes_=size))
    return records, clock


def generate_dataset(n_sessions: int, seed: int,
                     anomaly_rate: float = 0.0) -> list[LogRecord]:
    """Generate ``n_sessions`` sessions.

    ``anomaly_rate`` is the fraction of sessions that receive exactly one
    injected anomaly (0.0 for the normal-only training split).  Fully
    deterministic for a given ``seed``.
    """
    rng = np.random.default_rng(seed)
    clock = datetime(2026, 12, 1, 0, 0, 0)
    records: list[LogRecord] = []
    for session_id in range(n_sessions):
        events = _normal_session(rng)
        events = _add_benign_noise(rng, events)
        if anomaly_rate > 0 and rng.random() < anomaly_rate:
            atype = ANOMALY_TYPES[rng.choice(len(ANOMALY_TYPES),
                                              p=_ANOMALY_WEIGHTS)]
            events = _inject(rng, events, atype)
        rendered, clock = _render(rng, events, session_id, clock)
        records.extend(rendered)
    return records

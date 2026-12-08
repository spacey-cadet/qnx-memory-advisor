"""Baseline learning and anomaly detection for plumbedge.

Usage:
    python3 -m plumbedge baseline real_idle.jsonl --out baseline.json
    python3 -m plumbedge analyze run.jsonl --baseline baseline.json

Processes are keyed by NAME, not pid, because pids change on every restart
(sshd-session and sh get a new pid per login). Memory of same-named processes
is summed per timestamp.

Three findings, all using the Finding class from analysis.py:
  new_process       a name that is not in the baseline
  missing_process   a baseline name that is gone at the end of the run
  memory_deviation  recent memory far above the baseline's normal range
"""

from __future__ import annotations

import json
import statistics
from typing import Dict, List, Optional

from .analysis import Finding, fmt_kb

# Never reported as new/missing/deviating. Extend with --ignore on the CLI.
DEFAULT_IGNORE = {
    "procnto-smp-instr",  # kernel, rss_kb is always 0
    "procnto",
    "memagent",           # our own agent
    "sshd-session",       # one per login
    "sh",
    "ksh",
}

# Processes that must never be touched by any future failsafe action.
PROTECTED_PREFIXES = ("procnto", "io-sock", "devb-", "pci-server", "slogger2")


def _memory_rows(rows: List[Dict]) -> List[Dict]:
    return [r for r in rows if r.get("type") not in ("frame", "request")]


def _series_by_name(rows: List[Dict], ignore: set) -> Dict[str, Dict[float, float]]:
    """name -> {ts: total rss_kb of all processes with that name at ts}."""
    out: Dict[str, Dict[float, float]] = {}
    for r in _memory_rows(rows):
        if r["name"] in ignore:
            continue
        per_ts = out.setdefault(r["name"], {})
        per_ts[r["ts"]] = per_ts.get(r["ts"], 0.0) + float(r["rss_kb"])
    return out


def build_baseline(rows: List[Dict], ignore: Optional[set] = None) -> Dict:
    ignore = DEFAULT_IGNORE | (ignore or set())
    series = _series_by_name(rows, ignore)
    procs = {}
    for name, per_ts in series.items():
        ys = [per_ts[t] for t in sorted(per_ts)]
        procs[name] = {
            "median_kb": round(statistics.median(ys), 1),
            "max_kb": round(max(ys), 1),
            "samples": len(ys),
        }
    n_ts = len({r["ts"] for r in _memory_rows(rows)})
    return {"version": 1, "samples": n_ts, "processes": procs}


def save_baseline(baseline: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(baseline, fh, indent=2, sort_keys=True)


def load_baseline(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def detect_anomalies(
    rows: List[Dict],
    baseline: Dict,
    ignore: Optional[set] = None,
    ratio: float = 1.5,        # recent median must exceed baseline max by this factor...
    min_delta_kb: float = 1024.0,  # ...and by at least this much (small procs are noisy)
    critical_ratio: float = 3.0,
) -> List[Finding]:
    ignore = DEFAULT_IGNORE | (ignore or set())
    series = _series_by_name(rows, ignore)
    known = baseline.get("processes", {})
    findings: List[Finding] = []

    all_ts = sorted({r["ts"] for r in _memory_rows(rows)})
    if len(all_ts) < 3:
        return findings
    last_ts = all_ts[-1]
    gaps = [b - a for a, b in zip(all_ts, all_ts[1:])]
    interval = statistics.median(gaps) if gaps else 0.0

    # new processes
    for name in sorted(series):
        if name not in known:
            kb = series[name][max(series[name])]
            findings.append(Finding(
                "warning", "new_process", name,
                "Process not seen in the baseline",
                f"'{name}' is running ({fmt_kb(kb)}) but was not present when the "
                "baseline was recorded.",
                "If this is expected (a new service or workload), re-record the baseline. "
                "If not, find out what started it and why.",
                {"rss_kb": round(kb)},
            ))

    # missing processes
    for name, info in sorted(known.items()):
        if name in ignore:
            continue
        per_ts = series.get(name)
        gone = per_ts is None or max(per_ts) < last_ts - 1.5 * interval
        if gone:
            protected = name.startswith(PROTECTED_PREFIXES)
            findings.append(Finding(
                "critical" if protected else "warning", "missing_process", name,
                "Baseline process is no longer running",
                f"'{name}' normally runs (about {fmt_kb(info['median_kb'])}) but is absent "
                "at the end of this run. It exited, crashed or was killed.",
                "Check the system log (slog2info) and any core dumps for the exit reason. "
                "If it should be restarted automatically, put it under your platform's "
                "process supervisor (for example QNX HAM).",
                {"baseline_median_kb": info["median_kb"]},
            ))

    # memory deviation
    for name, per_ts in sorted(series.items()):
        info = known.get(name)
        if not info:
            continue
        ys = [per_ts[t] for t in sorted(per_ts)]
        recent = statistics.median(ys[-min(5, len(ys)):])
        limit = info["max_kb"]
        if recent > limit * ratio and recent - limit >= min_delta_kb:
            factor = recent / limit if limit > 0 else float("inf")
            findings.append(Finding(
                "critical" if factor >= critical_ratio else "warning",
                "memory_deviation", name,
                "Memory far above its normal range",
                f"'{name}' now uses {fmt_kb(recent)}; its baseline maximum was "
                f"{fmt_kb(limit)} ({factor:.1f}x).",
                "Compare with the leak and growth findings for this process. If the workload "
                "legitimately changed, re-record the baseline; otherwise contain it with a "
                "memory limit and restart it from a supervisor.",
                {"recent_kb": round(recent), "baseline_max_kb": round(limit)},
            ))
    return findings

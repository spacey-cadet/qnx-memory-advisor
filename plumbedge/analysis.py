"""Rule-based analysis of memory samples: detect, diagnose, recommend.

Input is a list of sample dicts (see generator.py for the fields). Only ts,
pid, name and rss_kb are required; every check is skipped when the fields it
needs are missing, so the real agent can start small and add metrics later.

NOTE: the recommendations name generic techniques. Once the real QNX 8.0
metrics and tools are confirmed (Week 1), tighten the wording to the exact
QNX utilities and APIs.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def fmt_kb(kb: float) -> str:
    kb = float(kb)
    sign = "-" if kb < 0 else ""
    kb = abs(kb)
    if kb >= 1024 * 1024:
        return f"{sign}{kb / 1024 / 1024:.2f} GB"
    if kb >= 1024:
        return f"{sign}{kb / 1024:.1f} MB"
    return f"{sign}{kb:.0f} KB"


def fmt_minutes(m: float) -> str:
    if m < 1:
        return "under a minute"
    if m < 90:
        return f"about {m:.0f} min"
    return f"about {m / 60:.1f} h"


def linreg(xs: List[float], ys: List[float]) -> Tuple[float, float, float]:
    """Least squares line. Returns (slope, intercept, r_squared).

    A flat series returns r_squared 0, because a flat line is not evidence of
    a trend.
    """
    n = len(xs)
    if n < 2:
        return 0.0, (ys[0] if ys else 0.0), 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return 0.0, my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    r2 = 0.0 if syy == 0 else (sxy * sxy) / (sxx * syy)
    return slope, intercept, r2


def _parse_frame(d: Dict) -> Dict:
    """Validate a latency row ("type":"frame"). Raises ValueError/KeyError/TypeError."""
    d["ts"] = float(d["ts"])
    d["pid"] = int(d["pid"])
    d["name"] = str(d["name"])
    d["total_ms"] = float(d["total_ms"])
    d["deadline_ms"] = float(d["deadline_ms"])
    d["late_ms"] = float(d.get("late_ms") or 0.0)
    d["dropped"] = int(d.get("dropped") or 0)
    d["cpu_ms"] = None if d.get("cpu_ms") is None else float(d["cpu_ms"])
    stages = d.get("stages") or {}
    if not isinstance(stages, dict):
        raise TypeError("stages must be an object")
    d["stages"] = {str(k): float(v) for k, v in stages.items()}
    return d


def _parse_request(d: Dict) -> Dict:
    """Validate an LLM request row ("type":"request"). Raises on bad input."""
    d["ts"] = float(d["ts"])
    d["pid"] = int(d["pid"])
    d["name"] = str(d["name"])
    d["ttft_ms"] = float(d["ttft_ms"])
    d["prompt_tokens"] = int(d["prompt_tokens"])
    d["output_tokens"] = int(d.get("output_tokens") or 0)
    d["total_ms"] = float(d.get("total_ms") or 0.0)
    d["tps"] = None if d.get("tps") is None else float(d["tps"])
    d["kv_kb"] = None if not d.get("kv_kb") else float(d["kv_kb"])
    return d


def load_samples(path: str) -> Tuple[List[Dict], int]:
    """Read JSON lines from a file (or '-' for stdin). Returns (rows, bad_lines).

    Memory rows need ts, pid, name and rss_kb. Latency rows have "type":"frame"
    (latency.py) and LLM rows "type":"request" (llm.py). All kinds can be mixed
    in one file; analyze() splits them.
    """
    handle = sys.stdin if path == "-" else open(path, "r", encoding="utf-8")
    rows: List[Dict] = []
    bad = 0
    try:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                if d.get("type") == "frame":
                    rows.append(_parse_frame(d))
                    continue
                if d.get("type") == "request":
                    rows.append(_parse_request(d))
                    continue
                d["ts"] = float(d["ts"])
                d["pid"] = int(d["pid"])
                d["name"] = str(d["name"])
                d["rss_kb"] = float(d["rss_kb"])
                rows.append(d)
            except (ValueError, KeyError, TypeError, AttributeError):
                bad += 1
    finally:
        if handle is not sys.stdin:
            handle.close()
    return rows, bad


# --------------------------------------------------------------------------
# data classes
# --------------------------------------------------------------------------


@dataclass
class Thresholds:
    min_samples: int = 12
    tail_frac: float = 0.7  # ignore the first 30% (warm-up) when judging trends
    min_window_min: float = 2.0
    leak_min_slope_kb_min: float = 100.0
    leak_min_r2: float = 0.85
    leak_min_rel_growth: float = 0.03
    stack_ratio: float = 4.0
    stack_min_waste_kb: float = 128.0
    stack_warn_waste_kb: float = 512.0
    stack_full_frac: float = 0.85
    frag_ratio: float = 1.8
    frag_min_waste_kb: float = 8 * 1024
    spike_ratio: float = 1.5
    spike_min_delta_kb: float = 20 * 1024
    spike_max_frac: float = 0.15
    nolimit_share: float = 0.25
    sys_min_decline_kb_min: float = 50.0
    tte_critical_min: float = 15.0
    tte_warning_min: float = 60.0
    headroom_critical_pct: float = 10.0
    headroom_warning_pct: float = 20.0
    inference_regex: str = r"infer|llm|llama|onnx|tflite|ncnn|model|ai_|_ai|ml_|_ml"


@dataclass
class Finding:
    severity: str  # critical | warning | info
    kind: str
    process: str  # process name, or "system"
    title: str
    detail: str
    recommendation: str
    evidence: Dict = field(default_factory=dict)


@dataclass
class Proc:
    pid: int
    name: str
    rows: List[Dict]

    def values(self, key: str) -> Tuple[List[float], List[float]]:
        """(minutes, values) for rows that have a non-null value for key."""
        xs, ys = [], []
        for r in self.rows:
            v = r.get(key)
            if v is not None:
                xs.append(r["ts"] / 60.0)
                ys.append(float(v))
        return xs, ys

    @property
    def last(self) -> Dict:
        return self.rows[-1]


@dataclass
class Report:
    findings: List[Finding]
    summary: Dict

    def to_dict(self) -> Dict:
        return {"summary": self.summary, "findings": [asdict(f) for f in self.findings]}


def group_by_process(rows: List[Dict]) -> List[Proc]:
    groups: Dict[Tuple[int, str], List[Dict]] = {}
    for r in rows:
        groups.setdefault((r["pid"], r["name"]), []).append(r)
    procs = []
    for (pid, name), rs in groups.items():
        rs.sort(key=lambda r: r["ts"])
        procs.append(Proc(pid, name, rs))
    procs.sort(key=lambda p: p.pid)
    return procs


def _tail(xs: List[float], ys: List[float], frac: float):
    start = int(len(xs) * (1 - frac))
    return xs[start:], ys[start:]


def _edge_mean(ys: List[float], first: bool, k: int = 5) -> float:
    k = max(1, min(k, len(ys)))
    chunk = ys[:k] if first else ys[-k:]
    return sum(chunk) / len(chunk)


def _despike(ys: List[float]) -> List[float]:
    """3-point running median: removes one-sample spikes, keeps real trends."""
    if len(ys) < 3:
        return list(ys)
    out = list(ys)
    for i in range(1, len(ys) - 1):
        out[i] = statistics.median(ys[i - 1 : i + 2])
    return out


# --------------------------------------------------------------------------
# per-process trend statistics
# --------------------------------------------------------------------------


def growth_stats(p: Proc, cfg: Thresholds) -> Optional[Dict]:
    """Trend of heap use (or rss when heap is not reported) over the tail window."""
    key = "heap_used_kb" if p.rows[0].get("heap_used_kb") is not None else "rss_kb"
    xs, ys = p.values(key)
    ys = _despike(ys)
    if len(xs) < cfg.min_samples:
        return None
    tx, ty = _tail(xs, ys, cfg.tail_frac)
    window = tx[-1] - tx[0]
    if window <= 0:
        return None
    slope, _, r2 = linreg(tx, ty)
    mean = statistics.fmean(ty)
    k = len(tx) // 3
    if k >= 4:
        last_third_slope, _, _ = linreg(tx[-k:], ty[-k:])
    else:
        last_third_slope = slope
    return {
        "key": key,
        "slope_kb_min": slope,
        "r2": r2,
        "window_min": window,
        "rel_growth": (slope * window / mean) if mean > 0 else 0.0,
        "start_kb": _edge_mean(ty, True),
        "end_kb": _edge_mean(ty, False),
        "flattening": slope > 0 and last_third_slope < 0.5 * slope,
    }


def is_leak(stats: Optional[Dict], cfg: Thresholds) -> bool:
    return bool(
        stats
        and stats["slope_kb_min"] >= cfg.leak_min_slope_kb_min
        and stats["r2"] >= cfg.leak_min_r2
        and stats["rel_growth"] >= cfg.leak_min_rel_growth
        and not stats["flattening"]
    )


# --------------------------------------------------------------------------
# detectors
# --------------------------------------------------------------------------


def detect_leak(p: Proc, stats: Dict, cfg: Thresholds) -> Finding:
    inference = re.search(cfg.inference_regex, p.name, re.I) is not None
    what = "heap use" if stats["key"] == "heap_used_kb" else "memory use"
    detail = (
        f"{what.capitalize()} rose from {fmt_kb(stats['start_kb'])} to "
        f"{fmt_kb(stats['end_kb'])} over {stats['window_min']:.0f} min, about "
        f"{fmt_kb(stats['slope_kb_min'])}/min on a steady trend "
        f"(R² = {stats['r2']:.2f})."
    )
    severity = "warning"
    limit = p.last.get("limit_kb")
    if limit:
        remaining = float(limit) - stats["end_kb"]
        minutes = remaining / stats["slope_kb_min"]
        detail += f" At this rate it reaches its {fmt_kb(limit)} limit in {fmt_minutes(minutes)}."
        if minutes < cfg.tte_critical_min:
            severity = "critical"
    if inference:
        title = "Memory grows with every request (inference workload)"
        rec = (
            "Per-request memory is not being released. Check that the KV cache and output "
            "buffers are freed or reused between requests, allocate the cache once at "
            "startup at a fixed context length, cap the context length, and reset the "
            "session periodically until the root cause is fixed."
        )
        kind = "inference_growth"
    else:
        title = "Memory leak suspected"
        rec = (
            "Find the allocation that is never freed: run the process under a leak "
            "detector and compare live allocations over time (SDP 8.0 ships a Valgrind "
            "package for the target; check the SDP docs for other malloc debugging "
            "options). To contain it meanwhile, set a memory limit and have a supervisor "
            "restart the service when it is reached."
        )
        kind = "leak"
    return Finding(
        severity,
        kind,
        p.name,
        title,
        detail,
        rec,
        {
            "slope_kb_per_min": round(stats["slope_kb_min"], 1),
            "r2": round(stats["r2"], 3),
            "start_kb": round(stats["start_kb"]),
            "end_kb": round(stats["end_kb"]),
            "window_min": round(stats["window_min"], 1),
        },
    )


def detect_stack(p: Proc, cfg: Thresholds) -> List[Finding]:
    reserved = p.last.get("stack_reserved_kb")
    peak = p.last.get("stack_peak_kb")
    if not reserved or peak is None:
        return []
    reserved, peak = float(reserved), float(peak)
    out = []
    if peak >= cfg.stack_full_frac * reserved:
        rec_kb = int(math.ceil(peak * 1.5 / 4) * 4)
        out.append(
            Finding(
                "warning",
                "stack_nearly_full",
                p.name,
                "Stack is close to overflowing",
                f"Stack peak is {fmt_kb(peak)} of {fmt_kb(reserved)} reserved "
                f"({100 * peak / reserved:.0f}%).",
                f"Increase the stack to about {fmt_kb(rec_kb)} (1.5x the observed peak) and "
                "look for deep recursion or large stack buffers that could move to the heap.",
                {"reserved_kb": reserved, "peak_kb": peak},
            )
        )
        return out
    waste = reserved - peak
    if peak > 0 and reserved / peak >= cfg.stack_ratio and waste >= cfg.stack_min_waste_kb:
        rec_kb = max(64, int(math.ceil(peak * 2 / 4) * 4))
        out.append(
            Finding(
                "warning" if waste >= cfg.stack_warn_waste_kb else "info",
                "oversized_stack",
                p.name,
                "Stack is much larger than needed",
                f"{fmt_kb(reserved)} of stack is reserved but the peak ever used is "
                f"{fmt_kb(peak)} ({fmt_kb(waste)} idle).",
                f"Reduce the stack to about {fmt_kb(rec_kb)} (2x the observed peak). Measure "
                "the peak under worst-case load first: an overflow is worse than wasted memory.",
                {"reserved_kb": reserved, "peak_kb": peak, "suggested_kb": rec_kb},
            )
        )
    return out


def detect_fragmentation(p: Proc, cfg: Thresholds) -> Optional[Finding]:
    ux, uy = p.values("heap_used_kb")
    rx, ry = p.values("heap_reserved_kb")
    if len(uy) < cfg.min_samples or len(ry) < cfg.min_samples:
        return None
    k = max(3, len(uy) // 5)
    used = statistics.median(uy[-k:])
    reserved = statistics.median(ry[-k:])
    if used <= 0:
        return None
    if reserved / used >= cfg.frag_ratio and reserved - used >= cfg.frag_min_waste_kb:
        return Finding(
            "warning",
            "fragmentation",
            p.name,
            "Heap holds far more memory than it uses",
            f"The process holds {fmt_kb(reserved)} of heap but only {fmt_kb(used)} is in use "
            f"({reserved / used:.1f}x). That points to fragmentation or over-reservation.",
            "Allocate the object sizes that churn from fixed-size pools or an arena, avoid "
            "many differently sized short-lived allocations, and return unused memory to the "
            "OS where the allocator supports it. As a stopgap, restart the process in a safe "
            "maintenance window.",
            {"reserved_kb": round(reserved), "used_kb": round(used)},
        )
    return None


def detect_spikes(p: Proc, cfg: Thresholds) -> Optional[Finding]:
    xs, ys = p.values("rss_kb")
    if len(ys) < cfg.min_samples:
        return None
    median = statistics.median(ys)
    peak = max(ys)
    if median <= 0:
        return None
    if peak < cfg.spike_ratio * median or peak - median < cfg.spike_min_delta_kb:
        return None
    above = sum(1 for y in ys if y > 1.3 * median)
    frac = above / len(ys)
    if above == 0 or frac > cfg.spike_max_frac:
        return None
    return Finding(
        "warning",
        "spikes",
        p.name,
        "Short memory spikes",
        f"Memory normally sits near {fmt_kb(median)} but jumps to {fmt_kb(peak)} "
        f"in {above} of {len(ys)} samples ({100 * frac:.0f}% of the time).",
        "Allocate the burst buffer once at startup (or use a fixed-size pool) so the peak is "
        "reserved up front instead of surprising the system at runtime, size any memory "
        "limit above the peak, and avoid running the spiking work at the same moment as "
        "other heavy processes.",
        {"median_kb": round(median), "peak_kb": round(peak), "spike_samples": above},
    )


def detect_no_limit(procs: List[Proc], leaking: Dict[str, Dict], cfg: Thresholds) -> List[Finding]:
    out: List[Finding] = []
    quiet: List[str] = []
    last_ts = max((p.last["ts"] for p in procs), default=0.0)
    for p in procs:
        if p.last["ts"] < last_ts:
            continue  # exited during the run; do not judge its last sample
        if p.last.get("limit_kb") is not None:
            continue
        total = p.last.get("sys_total_kb")
        share = (p.last["rss_kb"] / total) if total else 0.0
        reasons = []
        if p.name in leaking:
            reasons.append("it is leaking")
        if share >= cfg.nolimit_share:
            reasons.append(f"it uses {100 * share:.0f}% of system RAM")
        if reasons:
            out.append(
                Finding(
                    "warning",
                    "no_memory_limit",
                    p.name,
                    "No memory limit set on a process that could starve the system",
                    f"No limit is configured and {' and '.join(reasons)}.",
                    "Set a hard memory limit (for example with setrlimit, or a memory "
                    "partition if your QNX image uses them) a little above the normal peak, so "
                    "a runaway process fails on its own instead of taking critical services "
                    "down with it.",
                    {"rss_kb": round(p.last["rss_kb"]), "share_of_ram": round(share, 3)},
                )
            )
        else:
            quiet.append(p.name)
    if quiet:
        counts: Dict[str, int] = {}
        for n in quiet:
            counts[n] = counts.get(n, 0) + 1
        shown = [f"{n} x{c}" if c > 1 else n for n, c in sorted(counts.items())]
        names = ", ".join(shown[:6]) + (f", and {len(shown) - 6} more" if len(shown) > 6 else "")
        out.append(
            Finding(
                "info",
                "no_memory_limit",
                "system",
                "Processes without a memory limit",
                f"{len(quiet)} process(es) have no limit configured ({names}), which is fine "
                "while they are healthy.",
                "Consider limits for services that are not safety-critical, so one bug cannot "
                "exhaust memory for everything else.",
                {"processes": quiet},
            )
        )
    return out


def _free_series(procs: List[Proc]) -> Tuple[List[float], List[float], float]:
    by_ts: Dict[float, Tuple[float, float]] = {}
    for p in procs:
        for r in p.rows:
            if r.get("sys_free_kb") is not None and r.get("sys_total_kb"):
                by_ts[r["ts"]] = (float(r["sys_free_kb"]), float(r["sys_total_kb"]))
    ts_sorted = sorted(by_ts)
    if not ts_sorted:
        return [], [], 0.0
    return [t / 60.0 for t in ts_sorted], [by_ts[t][0] for t in ts_sorted], by_ts[ts_sorted[-1]][1]


FORECAST_WINDOWS = (0.7, 0.4, 0.2)  # share of the run, newest samples; widest first


def forecast_fit(xs: List[float], free: List[float], cfg: Thresholds) -> Optional[Dict]:
    """Fit the whole tail and shorter recent windows, so a leak that started
    late is measured over the part where it is actually leaking. Of the windows
    that qualify, the best straight-line fit wins; on a near tie the widest.
    If none qualifies, the widest window is returned with the reason."""
    first_try = None
    good: List[Dict] = []
    for frac in FORECAST_WINDOWS:
        tx, ty = _tail(xs, free, frac)
        info = {"frac": frac, "points": len(tx), "ok": False, "reason": ""}
        if len(tx) < 4:
            info["reason"] = f"only {len(tx)} samples in this window (need 4)"
        elif tx[-1] - tx[0] < cfg.min_window_min:
            info["window_min"] = tx[-1] - tx[0]
            info["reason"] = (
                f"window is {tx[-1] - tx[0]:.1f} min long (need {cfg.min_window_min:.1f})"
            )
        else:
            slope, _, r2 = linreg(tx, ty)
            info.update(slope=slope, r2=r2, window_min=tx[-1] - tx[0])
            if -slope < cfg.sys_min_decline_kb_min:
                info["reason"] = (
                    f"free memory changes by {-slope:+.0f} KB/min "
                    f"(needs to fall by at least {cfg.sys_min_decline_kb_min:.0f})"
                )
            elif r2 < 0.7:
                info["reason"] = f"the fall is not steady enough (R2 {r2:.2f}, need 0.70)"
            else:
                info["ok"] = True
        if info["ok"]:
            good.append(info)
        first_try = first_try or info
    if good:
        best = max(g["r2"] for g in good)
        return next(g for g in good if g["r2"] >= best - 0.02)  # widest first
    return first_try


def explain_forecast(rows: List[Dict], cfg: Optional[Thresholds] = None) -> str:
    """Plain-text reason why the exhaustion forecast did or did not appear."""
    cfg = cfg or Thresholds()
    procs = group_by_process([r for r in rows if r.get("type") not in ("frame", "request")])
    xs, free, total = _free_series(procs)
    lines = ["Exhaustion forecast check", "-" * 25]
    if not xs:
        lines.append("No rows have both sys_free_kb and sys_total_kb, so no forecast is possible.")
        lines.append("The agent must send both fields (it does when run without errors).")
        return "\n".join(lines) + "\n"
    lines.append(
        f"{len(xs)} free-memory samples over {xs[-1] - xs[0]:.1f} min; "
        f"free went from {fmt_kb(free[0])} to {fmt_kb(free[-1])} of {fmt_kb(total)}."
    )
    if len(xs) < cfg.min_samples:
        lines.append(f"Too few samples: need at least {cfg.min_samples}.")
        return "\n".join(lines) + "\n"
    seen = []
    for frac in FORECAST_WINDOWS:
        tx, ty = _tail(xs, free, frac)
        if len(tx) >= 2 and tx[-1] > tx[0]:
            slope, _, r2 = linreg(tx, ty)
            seen.append(
                f"  last {int(frac * 100)}% of the run: {len(tx)} samples, {tx[-1] - tx[0]:.1f} min, "
                f"slope {slope:+.0f} KB/min, R2 {r2:.2f}"
            )
        else:
            seen.append(f"  last {int(frac * 100)}% of the run: too few samples")
    lines += seen
    fc = forecast_fit(xs, free, cfg)
    if fc and fc["ok"]:
        lines.append(f"Result: a forecast is produced (window: last {int(fc['frac'] * 100)}%).")
    else:
        lines.append(f"Result: no forecast. Widest window: {fc['reason']}.")
        lines.append(
            "Needed: at least "
            f"{cfg.min_window_min:.0f} min of data, a fall of {cfg.sys_min_decline_kb_min:.0f}+ KB/min "
            "and R2 >= 0.70 in at least one of the windows above. If the leak was stopped "
            "before the end of the run, free memory is flat at the end and no forecast is correct."
        )
    return "\n".join(lines) + "\n"


def detect_system(procs: List[Proc], leaking: Dict[str, Dict], cfg: Thresholds) -> List[Finding]:
    by_ts: Dict[float, Tuple[float, float]] = {}
    for p in procs:
        for r in p.rows:
            if r.get("sys_free_kb") is not None and r.get("sys_total_kb"):
                by_ts[r["ts"]] = (float(r["sys_free_kb"]), float(r["sys_total_kb"]))
    if len(by_ts) < cfg.min_samples:
        return []
    ts_sorted = sorted(by_ts)
    xs = [t / 60.0 for t in ts_sorted]
    free = [by_ts[t][0] for t in ts_sorted]
    total = by_ts[ts_sorted[-1]][1]
    free_now = _edge_mean(free, False)
    out: List[Finding] = []

    pct = 100.0 * free_now / total
    if pct < cfg.headroom_warning_pct:
        sev = "critical" if pct < cfg.headroom_critical_pct else "warning"
        out.append(
            Finding(
                sev,
                "low_headroom",
                "system",
                "Low free memory",
                f"{fmt_kb(free_now)} free of {fmt_kb(total)} ({pct:.1f}%).",
                "Reduce the footprint before the next load spike: fix the leaking processes "
                "listed here, shrink oversized stacks and heaps, and for AI workloads use a "
                "smaller quantization or a shorter context (see the 'fit' command).",
                {"free_kb": round(free_now), "total_kb": round(total)},
            )
        )

    fc = forecast_fit(xs, free, cfg)
    if fc and fc["ok"]:
        slope, r2 = fc["slope"], fc["r2"]
        minutes = free_now / -slope
        if minutes < cfg.tte_critical_min:
            sev = "critical"
        elif minutes < cfg.tte_warning_min:
            sev = "warning"
        else:
            sev = "info"
        culprits = sorted(leaking.items(), key=lambda kv: -kv[1]["slope_kb_min"])[:3]
        detail = (
            f"Free memory is falling by about {fmt_kb(-slope)}/min (now {fmt_kb(free_now)}). "
            f"At this rate memory runs out in {fmt_minutes(minutes)}."
        )
        if culprits:
            detail += " Biggest growers: " + ", ".join(
                f"{n} (+{fmt_kb(s['slope_kb_min'])}/min)" for n, s in culprits
            ) + "."
        out.append(
            Finding(
                sev,
                "exhaustion_forecast",
                "system",
                f"Memory exhaustion forecast: {fmt_minutes(minutes)}",
                detail,
                "Fix or contain the growing processes first. Add a supervisor that "
                "restarts non-critical services (or your platform's high-availability "
                "tooling, if your image includes it) well before free memory reaches "
                "zero, and alert at a fixed time-to-exhaustion rather than a fixed "
                "percentage.",
                {
                    "decline_kb_per_min": round(-slope, 1),
                    "minutes_to_exhaustion": round(minutes, 1),
                    "r2": round(r2, 3),
                    "window_frac": fc["frac"],
                },
            )
        )
    return out


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------


def analyze(
    rows: List[Dict],
    cfg: Optional[Thresholds] = None,
    profile: str = "auto",
    llm_profile=None,
    baseline: Optional[Dict] = None,
) -> Report:
    """Analyze memory rows and, if present, frame rows (vision profile) and
    request rows (llm profile). profile: auto, vision or llm; auto picks by row type.
    llm_profile: an LlmProfile with custom budgets (the CLI uses it for --ttft-budget-ms)."""
    cfg = cfg or Thresholds()
    frames = [r for r in rows if r.get("type") == "frame"]
    requests = [r for r in rows if r.get("type") == "request"]
    rows = [r for r in rows if r.get("type") not in ("frame", "request")]
    procs = group_by_process(rows)
    findings: List[Finding] = []
    leaking: Dict[str, Dict] = {}
    proc_summaries = []
    last_ts = max((r["ts"] for r in rows), default=0.0)

    for p in procs:
        stats = growth_stats(p, cfg)
        leak = is_leak(stats, cfg)
        if leak:
            leaking[p.name] = stats
            findings.append(detect_leak(p, stats, cfg))
        findings.extend(detect_stack(p, cfg))
        frag = detect_fragmentation(p, cfg)
        if frag:
            findings.append(frag)
        if not leak:
            spike = detect_spikes(p, cfg)
            if spike:
                findings.append(spike)
        proc_summaries.append(
            {
                "pid": p.pid,
                "name": p.name,
                "rss_kb": p.last["rss_kb"],
                "trend_kb_per_min": round(stats["slope_kb_min"], 1) if stats else None,
                "limit_kb": p.last.get("limit_kb"),
                "leak": leak,
                "active": p.last["ts"] >= last_ts,  # still running at the last sample
            }
        )

    findings.extend(detect_no_limit(procs, leaking, cfg))
    findings.extend(detect_system(procs, leaking, cfg))
    latency: List[Dict] = []
    if frames:
        from .latency import analyze_frames  # imported here: latency.py imports this module
        from .profiles import get_profile

        vp = get_profile("vision" if profile == "auto" else profile)
        if not hasattr(vp, "stage_advice"):
            raise ValueError(f"profile '{profile}' does not apply to frame (vision) data")
        lat_findings, latency = analyze_frames(frames, vp, set(leaking))
        findings.extend(lat_findings)
    llm_summary: List[Dict] = []
    if requests:
        from .llm import analyze_requests
        from .profiles import get_profile as _gp

        lp = llm_profile or _gp("llm" if profile == "auto" else profile)
        if not hasattr(lp, "ttft_budget_ms"):
            raise ValueError(f"profile '{profile}' does not apply to request (llm) data")
        llm_findings, llm_summary = analyze_requests(requests, lp, set(leaking))
        findings.extend(llm_findings)
    if baseline:
        from .baseline import detect_anomalies  # imported here: baseline.py imports this module
        findings.extend(detect_anomalies(rows, baseline))
    findings.sort(key=lambda f: (SEVERITY_ORDER[f.severity], f.process))

    ts = [r["ts"] for r in (rows or frames or requests)]
    sys_total = next((r["sys_total_kb"] for r in reversed(rows) if r.get("sys_total_kb")), None)
    sys_free = next((r["sys_free_kb"] for r in reversed(rows) if r.get("sys_free_kb") is not None), None)
    summary = {
        "samples": len(rows),
        "processes": len(procs),
        "duration_min": round((max(ts) - min(ts)) / 60.0, 1) if ts else 0.0,
        "sys_total_kb": sys_total,
        "sys_free_kb": sys_free,
        "process_table": proc_summaries,
        "frames": len(frames),
        "latency": latency,
        "requests": len(requests),
        "llm": llm_summary,
    }
    return Report(findings, summary)


# --------------------------------------------------------------------------
# text report
# --------------------------------------------------------------------------

_COLORS = {"critical": "\033[1;31m", "warning": "\033[1;33m", "info": "\033[36m"}
_RESET = "\033[0m"


def format_report(report: Report, color: bool = False) -> str:
    s = report.summary
    lines = ["plumbedge report", "=" * 16]
    if s["samples"]:
        lines.append(
            f"{s['samples']} samples from {s['processes']} processes over {s['duration_min']} min"
        )
    if s.get("frames"):
        lines.append(f"{s['frames']} frames with latency data")
    if s.get("requests"):
        lines.append(f"{s['requests']} LLM requests")
    if s["sys_total_kb"] and s["sys_free_kb"] is not None:
        pct = 100.0 * s["sys_free_kb"] / s["sys_total_kb"]
        lines.append(
            f"System: {fmt_kb(s['sys_total_kb'])} total, {fmt_kb(s['sys_free_kb'])} free ({pct:.1f}%)"
        )
    if s["process_table"]:
        lines += ["", "Processes", "-" * 9]
        lines.append(f"{'name':<18}{'pid':>6}{'memory':>12}{'trend':>14}{'limit':>12}")
    exited = 0
    for r in s["process_table"]:
        if not r.get("active", True) and not r["leak"]:
            exited += 1
            continue
        trend = "n/a" if r["trend_kb_per_min"] is None else f"{fmt_kb(r['trend_kb_per_min'])}/min"
        limit = "none" if r["limit_kb"] is None else fmt_kb(r["limit_kb"])
        flag = "  <- leak" if r["leak"] else ""
        if not r.get("active", True):
            flag += "  (exited)"
        lines.append(
            f"{r['name']:<18}{r['pid']:>6}{fmt_kb(r['rss_kb']):>12}{trend:>14}{limit:>12}{flag}"
        )
    if exited:
        lines.append(f"({exited} process(es) that exited during the run are not listed)")
    lat = [x for x in s.get("latency", []) if not x.get("too_few")]
    if lat:
        lines += ["", "Latency", "-" * 7]
        lines.append(
            f"{'name':<18}{'frames':>8}{'budget':>9}{'p50':>8}{'p95':>8}{'p99':>8}"
            f"{'late':>7}{'drops':>7}{'wait p95':>10}"
        )
        for x in lat:
            wait = "n/a" if x["waiting_pct"] is None else f"{x['waiting_pct']:.0f}%"
            lines.append(
                f"{x['name']:<18}{x['frames']:>8}{x['deadline_ms']:>7.1f}ms{x['p50_ms']:>6.1f}ms"
                f"{x['p95_ms']:>6.1f}ms{x['p99_ms']:>6.1f}ms{100 * x['miss_rate']:>6.0f}%"
                f"{x['dropped']:>7}{wait:>9}"
            )
        lines.append("(late = share of frames over budget; wait p95 = time spent "
                     "waiting for the CPU, 95th percentile frame)")
    llm = [x for x in s.get("llm", []) if not x.get("too_few")]
    if llm:
        lines += ["", "LLM requests", "-" * 12]
        lines.append(
            f"{'name':<18}{'requests':>9}{'ttft p50':>10}{'ttft p95':>10}{'tok/s':>8}{'kv cache':>11}"
        )
        for x in llm:
            kv = "n/a" if x["kv_end_kb"] is None else fmt_kb(x["kv_end_kb"])
            lines.append(
                f"{x['name']:<18}{x['requests']:>9}{x['ttft_p50_ms']:>8.0f}ms{x['ttft_p95_ms']:>8.0f}ms"
                f"{x['tps_median']:>8.1f}{kv:>11}"
            )
    for x in s.get("llm", []):
        if x.get("too_few"):
            lines.append(f"({x['name']}: only {x['requests']} requests, too few to judge)")
    for x in s.get("latency", []):
        if x.get("too_few"):
            lines.append(f"({x['name']}: only {x['frames']} frames, too few to judge latency)")
    counts = {k: sum(1 for f in report.findings if f.severity == k) for k in SEVERITY_ORDER}
    lines += [
        "",
        f"Findings: {counts['critical']} critical, {counts['warning']} warning, {counts['info']} info",
        "-" * 9,
    ]
    if not report.findings:
        lines.append("No problems found.")
    for f in report.findings:
        tag = f"[{f.severity.upper()}]"
        if color:
            tag = f"{_COLORS[f.severity]}{tag}{_RESET}"
        lines += ["", f"{tag} {f.process}: {f.title}", f"  What: {f.detail}", f"  Fix:  {f.recommendation}"]
    return "\n".join(lines) + "\n"

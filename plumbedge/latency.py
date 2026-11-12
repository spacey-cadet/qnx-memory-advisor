"""Latency analysis for frame-based pipelines (the "vision" profile and friends).

Input rows (one per frame, written by agent/include/advhook.h):

    {"type":"frame","ts","pid","name","frame","dropped","late_ms",
     "stages":{"capture":..,"infer":..},"total_ms","cpu_ms","deadline_ms"}

total_ms is measured from the SCHEDULED start of the frame, so it includes
late_ms. For every frame that missed its deadline the analysis asks which of
three things delayed it most:

    late start   the frame began late (late_ms)
    contention   the pipeline thread was runnable but not running: the time
                 between its start and end, minus the CPU time it actually used
    compute      the frame needed more CPU time than usual; the stage whose
                 time grew most is blamed

The cause with the biggest share of the delay wins, per frame. Then the causes
are counted over all missed frames.
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Optional, Set, Tuple

from .analysis import Finding, fmt_minutes, linreg
from .profiles import LatencyProfile


def percentile(values: List[float], q: float) -> float:
    """q in 0..100, linear interpolation."""
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _group(frames: List[Dict]) -> List[Tuple[Tuple[int, str], List[Dict]]]:
    groups: Dict[Tuple[int, str], List[Dict]] = {}
    for r in frames:
        groups.setdefault((r["pid"], r["name"]), []).append(r)
    out = []
    for key in sorted(groups):
        groups[key].sort(key=lambda r: r["ts"])
        out.append((key, groups[key]))
    return out


def _busy_ms(r: Dict) -> float:
    return max(0.0, r["total_ms"] - (r.get("late_ms") or 0.0))


def _preempt_ms(r: Dict) -> Optional[float]:
    """Time the thread was runnable but not running. None if cpu_ms is missing."""
    if r.get("cpu_ms") is None:
        return None
    return max(0.0, _busy_ms(r) - r["cpu_ms"])


def _classify_missed(fr: List[Dict], missed: List[Dict], deadline: float) -> Dict:
    """Count the main cause of each missed frame.

    A frame that used more CPU time than the whole budget misses because of
    computation: even with no delays it would be late. Otherwise the work
    itself fits and the delay came from a late start or from waiting for the
    CPU, whichever is bigger.
    """
    good = [r for r in fr if r["total_ms"] <= deadline]
    stage_names = sorted({s for r in fr for s in r["stages"]})
    base_stage = {s: 0.0 for s in stage_names}
    if len(good) >= 5:  # grew compared with a typical on-time frame
        base_stage = {
            s: statistics.median(r["stages"][s] for r in good if s in r["stages"]) for s in stage_names
        }
    causes: Dict[str, int] = {}
    for r in missed:
        late = r.get("late_ms") or 0.0
        preempt = _preempt_ms(r)
        if preempt is None:  # no CPU clock: late start or a slow stage
            over = r["total_ms"] - deadline
            cause = "late_start" if late >= 0.5 * over else "compute"
        elif r["cpu_ms"] >= 0.98 * deadline:
            cause = "compute"
        else:
            cause = "late_start" if late > preempt else "contention"
        if cause == "compute":
            grown = {s: v - base_stage.get(s, 0.0) for s, v in r["stages"].items()}
            cause = f"stage:{max(grown, key=lambda k: grown[k])}" if grown else "compute"
        causes[cause] = causes.get(cause, 0) + 1
    return {"causes": causes}


def _cause_label(cause: str) -> str:
    if cause == "contention":
        return "waiting for the CPU"
    if cause == "late_start":
        return "late start"
    if cause.startswith("stage:"):
        return f"slow {cause[6:]} stage"
    return "extra computation"


def _creep(fr: List[Dict], profile: LatencyProfile) -> Optional[Dict]:
    n = len(fr)
    if n < 6 * 5:
        return None
    seg = n // 6
    xs, ys, parts = [], [], []
    for i in range(6):
        chunk = fr[i * seg : (i + 1) * seg if i < 5 else n]
        xs.append(statistics.median(r["ts"] for r in chunk) / 60.0)
        ys.append(statistics.median(r["total_ms"] for r in chunk))
        parts.append(chunk)
    window = xs[-1] - xs[0]
    if window < profile.creep_min_window_min:
        return None
    rise = ys[-1] - ys[0]
    if rise < profile.creep_min_abs_ms or ys[0] <= 0 or rise / ys[0] < profile.creep_min_rel:
        return None
    slope, _, r2 = linreg(xs, ys)
    if slope <= 0 or r2 < profile.creep_min_r2:
        return None
    diffs = [b - a for a, b in zip(ys, ys[1:])]
    if sum(1 for d in diffs if d > 0) < 4:
        return None
    if max(diffs) > profile.creep_max_step_share * rise:
        return None  # one jump, not a steady climb
    first = {}
    last = {}
    for s in {s for r in fr for s in r["stages"]}:
        first[s] = statistics.median(r["stages"][s] for r in parts[0] if s in r["stages"])
        last[s] = statistics.median(r["stages"][s] for r in parts[-1] if s in r["stages"])
    grown = {s: last[s] - first[s] for s in first if s in last}
    stage = max(grown, key=lambda s: grown[s]) if grown else None
    return {
        "start_ms": ys[0],
        "end_ms": ys[-1],
        "slope_ms_min": slope,
        "r2": r2,
        "window_min": window,
        "stage": stage,
        "stage_growth_ms": grown.get(stage, 0.0) if stage else 0.0,
    }


def analyze_frames(
    frames: List[Dict],
    profile: LatencyProfile,
    leaking: Optional[Set[str]] = None,
) -> Tuple[List[Finding], List[Dict]]:
    """Returns (findings, per-process latency summaries)."""
    leaking = leaking or set()
    findings: List[Finding] = []
    summaries: List[Dict] = []

    for (pid, name), fr in _group(frames):
        deadlines = [r["deadline_ms"] for r in fr if r.get("deadline_ms")]
        if len(fr) < profile.min_frames or not deadlines:
            summaries.append({"pid": pid, "name": name, "frames": len(fr), "too_few": True})
            continue
        deadline = statistics.median(deadlines)
        totals = [r["total_ms"] for r in fr]
        p50, p95, p99 = (percentile(totals, q) for q in (50, 95, 99))
        missed = [r for r in fr if r["total_ms"] > deadline]
        miss_rate = len(missed) / len(fr)
        dropped = int(sum(r.get("dropped") or 0 for r in fr))
        drop_rate = dropped / (len(fr) + dropped)

        has_cpu = all(r.get("cpu_ms") is not None for r in fr)
        waits = []
        if has_cpu:
            waits = [_preempt_ms(r) / _busy_ms(r) for r in fr if _busy_ms(r) > 0]
        wait_p95 = percentile(waits, 95)
        waiting = [w for w in waits if w >= profile.contention_frac]
        wait_share = len(waiting) / len(fr) if waits else 0.0
        wait_frac = statistics.median(waiting) if waiting else 0.0
        late_p95 = percentile([r.get("late_ms") or 0.0 for r in fr], 95)

        cls = _classify_missed(fr, missed, deadline) if missed else {"causes": {}}
        causes = cls["causes"]
        primary = max(causes, key=lambda k: causes[k]) if causes else None
        stage_med = {
            s: round(statistics.median(r["stages"][s] for r in fr if s in r["stages"]), 2)
            for s in sorted({s for r in fr for s in r["stages"]})
        }
        summaries.append(
            {
                "pid": pid,
                "name": name,
                "frames": len(fr),
                "deadline_ms": round(deadline, 2),
                "p50_ms": round(p50, 2),
                "p95_ms": round(p95, 2),
                "p99_ms": round(p99, 2),
                "miss_rate": round(miss_rate, 4),
                "dropped": dropped,
                "waiting_pct": round(100 * wait_p95, 1) if has_cpu else None,
                "primary_cause": primary,
                "stage_median_ms": stage_med,
            }
        )
        leak_note = ""
        if name in leaking:
            leak_note = (
                " This process is also leaking memory (see the memory findings), which can "
                "slow it down as the system runs short of free memory."
            )

        miss_sev = None
        if miss_rate >= profile.miss_warn_rate:
            miss_sev = "critical" if miss_rate >= profile.miss_crit_rate else "warning"

        contention = has_cpu and (
            wait_share >= profile.contention_min_share
            or (miss_sev and causes.get("contention", 0) >= 0.3 * len(missed))
        )

        # --- deadline misses -------------------------------------------------
        if miss_sev:
            breakdown = ", ".join(
                f"{_cause_label(c)} {100 * n / len(missed):.0f}%"
                for c, n in sorted(causes.items(), key=lambda kv: -kv[1])
            )
            if primary == "contention":
                rec = "Frames are being delayed by other work on the CPU; see the CPU contention finding."
            elif primary == "late_start":
                rec = profile.late_start_advice or "Frames start late; check scheduling priority."
            elif primary and primary.startswith("stage:"):
                rec = profile.advice_for_stage(primary[6:])
            else:
                rec = profile.generic_stage_advice
            detail = (
                f"{len(missed)} of {len(fr)} frames took longer than the {deadline:.1f} ms "
                f"budget. Frame time: median {p50:.1f} ms, 95th percentile {p95:.1f} ms, "
                f"99th percentile {p99:.1f} ms. {dropped} frame(s) were dropped "
                f"({100 * drop_rate:.1f}%). Cause of the misses: {breakdown}.{leak_note}"
            )
            findings.append(
                Finding(
                    miss_sev,
                    "deadline_miss",
                    name,
                    f"Missed the {deadline:.1f} ms frame deadline on {100 * miss_rate:.0f}% of frames",
                    detail,
                    rec,
                    {
                        "miss_rate": round(miss_rate, 4),
                        "p95_ms": round(p95, 2),
                        "dropped": dropped,
                        "causes": causes,
                        "deadline_ms": round(deadline, 2),
                    },
                )
            )

        # --- CPU contention --------------------------------------------------
        if contention:
            sev = "warning"
            if miss_sev == "critical" and primary == "contention":
                sev = "critical"
            elif not miss_sev:
                sev = "info"
            late_txt = (
                f" Frames also start up to {late_p95:.1f} ms late (95th percentile)."
                if late_p95 >= 0.05 * deadline
                else ""
            )
            findings.append(
                Finding(
                    sev,
                    "cpu_contention",
                    name,
                    "Pipeline is losing CPU time to other work",
                    f"In {100 * wait_share:.0f}% of frames the pipeline thread spent over "
                    f"{100 * profile.contention_frac:.0f}% of its time waiting for the CPU "
                    f"instead of running (median {100 * wait_frac:.0f}% in those frames).{late_txt}",
                    profile.contention_advice or "Raise the pipeline's priority above background work.",
                    {
                        "frames_affected_pct": round(100 * wait_share, 1),
                        "median_wait_pct": round(100 * wait_frac, 1),
                        "p95_late_ms": round(late_p95, 2),
                    },
                )
            )
        elif late_p95 >= profile.late_frac * deadline:
            findings.append(
                Finding(
                    "warning",
                    "late_start",
                    name,
                    "Frames start later than scheduled",
                    f"The 95th percentile start delay is {late_p95:.1f} ms, "
                    f"{100 * late_p95 / deadline:.0f}% of the {deadline:.1f} ms budget, "
                    "which eats the time left for processing.",
                    profile.late_start_advice,
                    {"p95_late_ms": round(late_p95, 2)},
                )
            )

        # --- latency creep ---------------------------------------------------
        creep = _creep(fr, profile)
        if creep:
            to_deadline = None
            sev = "warning"
            if creep["end_ms"] >= deadline:
                sev = "critical"
                tail = " It is already over the budget."
            else:
                to_deadline = (deadline - creep["end_ms"]) / creep["slope_ms_min"]
                if to_deadline < 15:
                    sev = "critical"
                tail = f" At this rate it reaches the {deadline:.1f} ms budget in {fmt_minutes(to_deadline)}."
            stage_txt = ""
            rec = profile.generic_stage_advice
            if creep["stage"] and creep["stage_growth_ms"] > 0.25 * (creep["end_ms"] - creep["start_ms"]):
                stage_txt = (
                    f" The {creep['stage']} stage grew the most (+{creep['stage_growth_ms']:.1f} ms)."
                )
                rec = profile.advice_for_stage(creep["stage"])
            if name in leaking:
                rec = (
                    "Fix the memory leak first (see the memory findings): the slowdown follows the "
                    "growing memory use. " + rec
                )
            findings.append(
                Finding(
                    sev,
                    "latency_creep",
                    name,
                    "Frame time keeps growing",
                    f"Median frame time rose from {creep['start_ms']:.1f} ms to "
                    f"{creep['end_ms']:.1f} ms over {creep['window_min']:.1f} min "
                    f"(+{creep['slope_ms_min']:.2f} ms/min).{tail}{stage_txt}{leak_note}",
                    rec,
                    {
                        "start_ms": round(creep["start_ms"], 2),
                        "end_ms": round(creep["end_ms"], 2),
                        "slope_ms_per_min": round(creep["slope_ms_min"], 3),
                        "r2": round(creep["r2"], 3),
                        "minutes_to_deadline": None if to_deadline is None else round(to_deadline, 1),
                        "grew_stage": creep["stage"],
                    },
                )
            )

        # --- tight budget ----------------------------------------------------
        if not miss_sev and p95 >= profile.tight_p95_frac * deadline:
            findings.append(
                Finding(
                    "info",
                    "tight_budget",
                    name,
                    "Almost no headroom in the frame budget",
                    f"95% of frames finish within {p95:.1f} ms of a {deadline:.1f} ms budget "
                    f"({100 * p95 / deadline:.0f}%). Any extra load will cause missed frames.",
                    "Cut work from the slowest stage now, or lower the frame rate or input "
                    "resolution, so a load spike does not turn into dropped frames.",
                    {"p95_ms": round(p95, 2), "deadline_ms": round(deadline, 2)},
                )
            )

    return findings, summaries

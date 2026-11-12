"""Analysis for LLM-style request/response workloads (the "llm" profile).

Input rows (one per request, written by agent/include/llmhook.h):

    {"type":"request","ts","pid","name","req","prompt_tokens","output_tokens",
     "ttft_ms","decode_ms","total_ms","tps","kv_kb"}

ttft_ms is the time to the first token (it includes the whole prompt
prefill), tps is the decode speed, kv_kb the KV cache size after the request
(optional). What is detected:

    slow_ttft         95th percentile time to first token over the budget
    low_tps           median decode speed under the minimum
    tps_degradation   decode speed falls steadily during the run
    ttft_creep        prefill cost per prompt token climbs steadily
    kv_growth         the KV cache grows with every request and is never reset
"""

from __future__ import annotations

import statistics
from typing import Dict, List, Optional, Set, Tuple

from .analysis import Finding, fmt_kb, fmt_minutes, linreg
from .latency import percentile
from .profiles import LlmProfile


def _group(rows: List[Dict]) -> List[Tuple[Tuple[int, str], List[Dict]]]:
    groups: Dict[Tuple[int, str], List[Dict]] = {}
    for r in rows:
        groups.setdefault((r["pid"], r["name"]), []).append(r)
    return [(k, sorted(groups[k], key=lambda r: r["ts"])) for k in sorted(groups)]


def _trend(
    xs_min: List[float], ys: List[float], rising: bool, min_rel: float, prof: LlmProfile
) -> Optional[Dict]:
    """Steady climb (or fall) of a series, judged on 6 segment medians.

    One big jump is a step change, not a trend, and is ignored.
    """
    n = len(ys)
    if n < 24:
        return None
    seg = n // 6
    sx, sy = [], []
    for i in range(6):
        lo, hi = i * seg, ((i + 1) * seg if i < 5 else n)
        sx.append(statistics.median(xs_min[lo:hi]))
        sy.append(statistics.median(ys[lo:hi]))
    sign = 1.0 if rising else -1.0
    change = (sy[-1] - sy[0]) * sign
    if sy[0] <= 0 or change <= 0 or change / sy[0] < min_rel:
        return None
    slope, _, r2 = linreg(sx, sy)
    if r2 < prof.creep_min_r2:
        return None
    diffs = [(b - a) * sign for a, b in zip(sy, sy[1:])]
    if sum(1 for d in diffs if d > 0) < 4 or max(diffs) > prof.creep_max_step_share * change:
        return None
    return {"start": sy[0], "end": sy[-1], "slope_per_min": slope, "r2": r2,
            "window_min": sx[-1] - sx[0], "rel": change / sy[0]}


def analyze_requests(
    rows: List[Dict], prof: LlmProfile, leaking: Optional[Set[str]] = None
) -> Tuple[List[Finding], List[Dict]]:
    leaking = leaking or set()
    findings: List[Finding] = []
    summaries: List[Dict] = []

    for (pid, name), rq in _group(rows):
        if len(rq) < prof.min_requests:
            summaries.append({"pid": pid, "name": name, "requests": len(rq), "too_few": True})
            continue
        ttfts = [r["ttft_ms"] for r in rq]
        t50, t95 = percentile(ttfts, 50), percentile(ttfts, 95)
        tps_rows = [r for r in rq if r.get("tps")]
        tps_med = statistics.median(r["tps"] for r in tps_rows) if tps_rows else 0.0
        prompts = [r["prompt_tokens"] for r in rq]
        prompt_med = statistics.median(prompts)
        rates = [r["prompt_tokens"] / (r["ttft_ms"] / 1000.0) for r in rq if r["ttft_ms"] > 0]
        prefill_rate = statistics.median(rates) if rates else 0.0
        kv_rows = [r for r in rq if r.get("kv_kb")]
        kv_end = kv_rows[-1]["kv_kb"] if kv_rows else None
        kv_slope_req = None

        leak_note = ""
        if name in leaking:
            leak_note = (
                " This process is also leaking memory (see the memory findings), which can "
                "slow it down as the system runs short of free memory."
            )

        # ---- KV cache growth --------------------------------------------
        kv = None
        if len(kv_rows) >= prof.min_requests:
            vals = [r["kv_kb"] for r in kv_rows]
            reset = any(b < 0.5 * a for a, b in zip(vals, vals[1:]))
            steps = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
            slope, _, r2 = linreg(list(range(len(vals))), vals)
            kv_slope_req = slope
            first = statistics.median(vals[: max(3, len(vals) // 6)])
            if (
                not reset
                and steps >= prof.kv_min_requests_growth
                and first > 0
                and vals[-1] / first - 1 >= prof.kv_min_rel_growth
                and r2 >= prof.kv_min_r2
                and slope > 0
            ):
                kv = {"start": first, "end": vals[-1], "slope": slope, "r2": r2, "n": len(vals)}

        summaries.append(
            {
                "pid": pid,
                "name": name,
                "requests": len(rq),
                "ttft_p50_ms": round(t50, 1),
                "ttft_p95_ms": round(t95, 1),
                "tps_median": round(tps_med, 2),
                "prefill_tok_s": round(prefill_rate, 1),
                "prompt_tokens_median": prompt_med,
                "kv_end_kb": kv_end,
                "kv_growth_kb_per_req": None if kv_slope_req is None else round(kv_slope_req, 1),
            }
        )

        # ---- slow time to first token -----------------------------------
        if t95 > prof.ttft_budget_ms:
            max_prompt = prefill_rate * prof.ttft_budget_ms / 1000.0
            findings.append(
                Finding(
                    "critical" if t95 > 2 * prof.ttft_budget_ms else "warning",
                    "slow_ttft",
                    name,
                    f"First token takes up to {t95 / 1000:.1f} s",
                    f"The 95th percentile time to first token is {t95:.0f} ms against a "
                    f"{prof.ttft_budget_ms:.0f} ms budget (median {t50:.0f} ms). The median prompt "
                    f"is {prompt_med:.0f} tokens and the prompt is processed at about "
                    f"{prefill_rate:.0f} tokens/s, so prompts longer than about "
                    f"{max_prompt:.0f} tokens cannot meet the budget.{leak_note}",
                    "Shorten the prompt (trim chat history, summarize old turns), cache the "
                    "shared prefix such as the system prompt so it is not processed again on "
                    "every request, or raise the prompt processing speed with a smaller or "
                    "lower-bit model (see the 'fit' command) and by giving the process more CPU "
                    "priority.",
                    {
                        "ttft_p95_ms": round(t95, 1),
                        "budget_ms": prof.ttft_budget_ms,
                        "prefill_tok_s": round(prefill_rate, 1),
                        "max_prompt_tokens": round(max_prompt),
                    },
                )
            )

        # ---- low decode speed -------------------------------------------
        if tps_rows and tps_med < prof.min_tps:
            findings.append(
                Finding(
                    "critical" if tps_med < 0.5 * prof.min_tps else "warning",
                    "low_tps",
                    name,
                    f"Slow generation: {tps_med:.1f} tokens/s",
                    f"The median decode speed is {tps_med:.1f} tokens/s, under the "
                    f"{prof.min_tps:.0f} tokens/s minimum.{leak_note}",
                    "Generation is limited by how fast the weights are read from memory. Use a "
                    "lower-bit quantization (it moves fewer bytes per token), a smaller model, "
                    "a shorter context, and check that the model sits in RAM (not paging) and "
                    "that the thread count matches the physical cores.",
                    {"tps_median": round(tps_med, 2), "min_tps": prof.min_tps},
                )
            )

        # ---- decode speed falling over the run --------------------------
        if len(tps_rows) >= 24:
            dec = _trend(
                [r["ts"] / 60.0 for r in tps_rows], [r["tps"] for r in tps_rows], False,
                prof.tps_drop_rel, prof,
            )
            if dec:
                sev, tail = "warning", ""
                if dec["slope_per_min"] < 0 and dec["end"] > prof.min_tps:
                    minutes = (dec["end"] - prof.min_tps) / -dec["slope_per_min"]
                    tail = f" At this rate it falls under {prof.min_tps:.0f} tokens/s in {fmt_minutes(minutes)}."
                    if minutes < 15:
                        sev = "critical"
                elif dec["end"] <= prof.min_tps:
                    sev, tail = "critical", " It is already under the minimum."
                cause = ""
                if kv:
                    cause = (
                        " The KV cache grew over the same period; every new token reads the "
                        "whole cache, so a cache that is never reset makes generation slower."
                    )
                findings.append(
                    Finding(
                        sev,
                        "tps_degradation",
                        name,
                        "Generation keeps getting slower",
                        f"Median decode speed fell from {dec['start']:.1f} to {dec['end']:.1f} "
                        f"tokens/s over {dec['window_min']:.1f} min.{tail}{cause}{leak_note}",
                        (
                            "Fix the KV cache growth first (reset or trim the session so the "
                            "context stops growing)."
                            if kv
                            else "Check for thermal throttling (CPU frequency dropping under "
                            "sustained load) and for other processes that started using CPU or "
                            "memory bandwidth during the run."
                        ),
                        {
                            "start_tps": round(dec["start"], 2),
                            "end_tps": round(dec["end"], 2),
                            "r2": round(dec["r2"], 3),
                            "kv_growth": bool(kv),
                        },
                    )
                )

        # ---- prefill cost creeping up -----------------------------------
        per_tok = [(r["ts"] / 60.0, r["ttft_ms"] / r["prompt_tokens"]) for r in rq if r["prompt_tokens"] > 0]
        cr = _trend([a for a, _ in per_tok], [b for _, b in per_tok], True, prof.ttft_creep_rel, prof)
        if cr and len(per_tok) >= 24:
            findings.append(
                Finding(
                    "warning",
                    "ttft_creep",
                    name,
                    "Prompt processing keeps getting slower",
                    f"The time to process a prompt token rose from {cr['start']:.2f} ms to "
                    f"{cr['end']:.2f} ms over {cr['window_min']:.1f} min (+{100 * cr['rel']:.0f}%), "
                    f"independent of prompt length.{leak_note}",
                    "Look for something that competes for CPU or memory over time: a leaking "
                    "process (see the memory findings), thermal throttling, or a growing "
                    "cache that is searched or copied for every prompt.",
                    {"start_ms_per_token": round(cr["start"], 3), "end_ms_per_token": round(cr["end"], 3)},
                )
            )

        # ---- KV cache growth finding ------------------------------------
        if kv:
            findings.append(
                Finding(
                    "warning",
                    "kv_growth",
                    name,
                    "KV cache grows with every request and is never reset",
                    f"The KV cache grew from {fmt_kb(kv['start'])} to {fmt_kb(kv['end'])} over "
                    f"{kv['n']} requests (about {fmt_kb(kv['slope'])} per request) with no drop "
                    f"in between.{leak_note}",
                    "Start a fresh context for each session or evict old tokens (sliding window "
                    "or truncating the history), cap the context length, allocate the cache "
                    "once at its maximum size at startup so growth cannot surprise the system, "
                    "and consider an 8-bit KV cache ('fit --kv-bits 8').",
                    {
                        "start_kb": round(kv["start"]),
                        "end_kb": round(kv["end"]),
                        "kb_per_request": round(kv["slope"], 1),
                        "r2": round(kv["r2"], 3),
                    },
                )
            )
    return findings, summaries

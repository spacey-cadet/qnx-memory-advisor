"""Synthetic memory samples that mimic what the QNX agent will send.

Format: JSON lines, one object per (timestamp, process). Fields:

    ts                 seconds since the start of the run
    pid, name          process identity
    rss_kb             resident memory
    heap_used_kb       heap actually in use
    heap_reserved_kb   heap the process holds from the OS
    stack_reserved_kb  stack size configured for the main thread
    stack_peak_kb      highest stack use seen so far (high-water mark)
    limit_kb           memory limit set on the process, or null
    sys_total_kb       total system RAM
    sys_free_kb        free system RAM

The fake run plants one problem per process so the analysis engine can be
tested before the real C/C++ agent exists:

    sensor_daemon, can_gateway  healthy (control group, should NOT be flagged)
    log_buffer_svc              steady leak (about 5 MB/min), no limit
    infer_engine                900 MB model plus a cache that grows per request
    ui_service                  2 MB stack reserved, 96 KB ever used
    camera_proc                 short, periodic memory spikes
    map_service                 holds 140 MB of heap but uses 40 MB
"""

from __future__ import annotations

import json
import random
from typing import Callable, Dict, List, Optional, TextIO

MB = 1024  # KB per MB


def _build_processes(rng: random.Random, interval_s: float) -> List[Dict]:
    samples_per_min = 60.0 / interval_s
    leak_kb_per_sample = 5 * MB / samples_per_min  # 5 MB per minute
    request_every = max(1, int(round(20 / interval_s)))  # one request per 20 s
    kv_step_kb = 700  # cache that is never released, per request
    spike_period = max(8, int(180 / interval_s))  # a spike every 3 minutes

    def g(scale: float) -> float:
        return rng.gauss(0, scale)

    def sensor(i: int):
        used = 6 * MB + g(40)
        reserved = used * 1.15
        return used, reserved, reserved + 10 * MB + g(30)

    def can(i: int):
        used = 4 * MB + g(30)
        reserved = used * 1.15
        return used, reserved, reserved + 8 * MB + g(30)

    def logger(i: int):
        used = 24 * MB + leak_kb_per_sample * i + g(60)
        reserved = used * 1.1
        return used, reserved, reserved + 6 * MB + g(30)

    def infer(i: int):
        used = 900 * MB + kv_step_kb * (i // request_every) + g(200)
        reserved = used * 1.02
        return used, reserved, reserved + 30 * MB + g(100)

    def ui(i: int):
        used = 30 * MB + g(50)
        reserved = used * 1.1
        return used, reserved, reserved + 8 * MB + g(30)

    def camera(i: int):
        spiking = (i % spike_period) in (spike_period - 6, spike_period - 5)
        used = 22 * MB + (65 * MB if spiking else 0) + g(60)
        reserved = used * 1.1
        return used, reserved, reserved + 6 * MB + g(30)

    def maps(i: int):
        used = 40 * MB + g(80)
        reserved = 140 * MB
        return used, reserved, reserved + 10 * MB + g(40)

    def spec(pid, name, fn, stack_reserved, stack_peak, limit_mb):
        return {
            "pid": pid,
            "name": name,
            "fn": fn,
            "stack_reserved_kb": stack_reserved,
            "stack_peak_kb": stack_peak,
            "limit_kb": None if limit_mb is None else limit_mb * MB,
        }

    return [
        spec(101, "sensor_daemon", sensor, 128, 48, 64),
        spec(102, "can_gateway", can, 128, 60, 32),
        spec(110, "log_buffer_svc", logger, 256, 80, None),
        spec(120, "infer_engine", infer, 1024, 512, None),
        spec(130, "ui_service", ui, 2048, 96, 128),
        spec(140, "camera_proc", camera, 512, 200, None),
        spec(150, "map_service", maps, 512, 150, 256),
    ]


def generate_rows(
    duration_s: float = 1800,
    interval_s: float = 5,
    seed: int = 42,
    sys_total_mb: int = 2048,
    os_base_mb: int = 350,
) -> List[Dict]:
    """Return the fake samples as a list of dicts (deterministic for a seed)."""
    rng = random.Random(seed)
    procs = _build_processes(rng, interval_s)
    total_kb = sys_total_mb * MB
    steps = int(duration_s // interval_s)
    rows: List[Dict] = []
    for i in range(steps):
        ts = round(i * interval_s, 1)
        vals = [(p, p["fn"](i)) for p in procs]
        rss_sum = sum(v[2] for _, v in vals)
        free = int(max(0, total_kb - os_base_mb * MB - rss_sum + rng.gauss(0, 100)))
        for p, (used, reserved, rss) in vals:
            rows.append(
                {
                    "ts": ts,
                    "pid": p["pid"],
                    "name": p["name"],
                    "rss_kb": int(rss),
                    "heap_used_kb": int(used),
                    "heap_reserved_kb": int(max(reserved, used)),
                    "stack_reserved_kb": p["stack_reserved_kb"],
                    "stack_peak_kb": p["stack_peak_kb"],
                    "limit_kb": p["limit_kb"],
                    "sys_total_kb": total_kb,
                    "sys_free_kb": free,
                }
            )
    return rows


VISION_SCENARIOS = ("healthy", "contention", "leak", "slow-infer")


def generate_vision_rows(
    scenario: str = "healthy",
    duration_s: float = 120,
    fps: float = 30,
    seed: int = 42,
    sys_total_mb: int = 1024,
) -> List[Dict]:
    """Fake latency rows (and, for 'leak', memory rows) for a camera pipeline.

    Scenarios:
        healthy      ~21 ms of work per 33 ms frame, nothing wrong
        contention   a CPU hog runs between 30% and 70% of the run: the pipeline
                     gets about half the CPU, its CPU time stays the same
        leak         memory leaks and inference slows down as the run goes on
        slow-infer   the model needs 31 ms, so every frame misses its deadline
    """
    if scenario not in VISION_SCENARIOS:
        raise ValueError(f"unknown scenario '{scenario}'. Choose from: {', '.join(VISION_SCENARIOS)}")
    rng = random.Random(seed)
    period = 1000.0 / fps
    pid, name = 210, "vision_sim"
    total_kb = sys_total_mb * MB
    rows: List[Dict] = []
    t = 0.0  # scheduled start of the next frame, ms
    frame = 0
    pending = 0
    next_mem_ts = 0.0
    leaked_kb = 0.0
    run_ms = duration_s * 1000.0
    while t < run_ms:
        progress = t / run_ms
        cap = max(0.2, rng.gauss(1.5, 0.08))
        pre = max(0.5, rng.gauss(4.0, 0.15))
        inf = max(1.0, rng.gauss(14.0, 0.4))
        act = max(0.1, rng.gauss(0.8, 0.05))
        if scenario == "slow-infer":
            inf = max(1.0, rng.gauss(31.0, 0.6))
        elif scenario == "leak":
            inf += 14.0 * progress  # grows from 14 to 28 ms
        cpu = [cap, pre, inf, act]
        wall = list(cpu)
        late = max(0.0, rng.gauss(0.15, 0.05))
        if scenario == "contention" and 0.3 <= progress < 0.7:
            # sharing the core with a hog: the thread runs about half of the time
            share = min(0.9, max(0.3, rng.gauss(0.5, 0.08)))
            wall = [c / share for c in cpu]
            late += rng.uniform(0.0, 6.0)
        total = late + sum(wall)
        rows.append(
            {
                "type": "frame",
                "ts": round(t / 1000.0, 3),
                "pid": pid,
                "name": name,
                "frame": frame,
                "dropped": pending,
                "late_ms": round(late, 3),
                "stages": {
                    "capture": round(wall[0], 3),
                    "preprocess": round(wall[1], 3),
                    "infer": round(wall[2], 3),
                    "act": round(wall[3], 3),
                },
                "total_ms": round(total, 3),
                "cpu_ms": round(sum(cpu), 3),
                "deadline_ms": round(period, 3),
            }
        )
        pending = int(total // period)
        t += (pending + 1) * period
        frame += 1
        if scenario == "leak":
            leaked_kb += 17.0  # about 0.5 MB/s at 30 fps
            if t >= next_mem_ts:  # a memory sample every 2 s, like the agent
                free = max(0.0, total_kb - 350 * MB - 60 * MB - leaked_kb)
                rows.append(
                    {
                        "ts": round(t / 1000.0, 1),
                        "pid": pid,
                        "name": name,
                        "rss_kb": int(60 * MB + leaked_kb),
                        "sys_total_kb": total_kb,
                        "sys_free_kb": int(free),
                    }
                )
                next_mem_ts = t + 2000.0
    return rows


LLM_SCENARIOS = ("healthy", "slow-prefill", "kv-growth", "slowdown")


def generate_llm_rows(
    scenario: str = "healthy",
    duration_s: float = 600,
    seed: int = 42,
    sys_total_mb: int = 4096,
) -> List[Dict]:
    """Fake request rows (and, for 'kv-growth', memory rows) for an LLM server.

    Scenarios:
        healthy       short prompts, 12 tokens/s, cache reset every 8 requests
        slow-prefill  long prompts: the first token takes 4-6 s
        kv-growth     the KV cache is never reset, so it grows and decoding slows
        slowdown      decoding gets slower with time (for example thermal throttling)
    """
    if scenario not in LLM_SCENARIOS:
        raise ValueError(f"unknown scenario '{scenario}'. Choose from: {', '.join(LLM_SCENARIOS)}")
    rng = random.Random(seed)
    pid, name = 220, "llm_sim"
    kv_per_token = 112.0  # KB, about a 1B-parameter model
    total_kb = sys_total_mb * MB
    rows: List[Dict] = []
    t, req, cache_tokens = 0.0, 0, 0
    next_mem = 0.0
    while t < duration_s:
        progress = t / duration_s
        prompt = int(rng.uniform(100, 300))
        if scenario == "slow-prefill":
            prompt = int(rng.uniform(1600, 2600))
        out = 48
        if scenario != "kv-growth" and req % 8 == 0:
            cache_tokens = 0  # reset
        cache_tokens += prompt + out
        prefill_ms_tok = max(0.5, rng.gauss(2.0, 0.08))
        ttft = prompt * prefill_ms_tok + rng.gauss(30, 5)
        decode_ms_tok = max(10.0, rng.gauss(83.0, 3.0))  # about 12 tokens/s
        if scenario == "kv-growth":
            decode_ms_tok *= 1.0 + 1.2 * progress  # attention over a growing cache
            ttft *= 1.0 + 0.8 * progress
        elif scenario == "slowdown":
            decode_ms_tok *= 1.0 + 1.5 * progress
        decode = decode_ms_tok * (out - 1)
        rows.append(
            {
                "type": "request",
                "ts": round(t, 3),
                "pid": pid,
                "name": name,
                "req": req,
                "prompt_tokens": prompt,
                "output_tokens": out,
                "ttft_ms": round(ttft, 3),
                "decode_ms": round(decode, 3),
                "total_ms": round(ttft + decode, 3),
                "tps": round((out - 1) / (decode / 1000.0), 3),
                "kv_kb": int(cache_tokens * kv_per_token),
            }
        )
        t += (ttft + decode) / 1000.0 + rng.uniform(1.0, 3.0)
        req += 1
        if scenario == "kv-growth" and t >= next_mem:
            rows.append(
                {
                    "ts": round(t, 1),
                    "pid": pid,
                    "name": name,
                    "rss_kb": int(900 * MB + cache_tokens * kv_per_token),
                    "sys_total_kb": total_kb,
                    "sys_free_kb": int(total_kb - 350 * MB - 900 * MB - cache_tokens * kv_per_token),
                }
            )
            next_mem = t + 5.0
    return rows


def write_jsonl(rows: List[Dict], out: TextIO) -> None:
    for r in rows:
        out.write(json.dumps(r, separators=(",", ":")) + "\n")

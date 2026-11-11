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


def write_jsonl(rows: List[Dict], out: TextIO) -> None:
    for r in rows:
        out.write(json.dumps(r, separators=(",", ":")) + "\n")

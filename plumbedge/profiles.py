"""Workload profiles: what "healthy" means for each kind of edge-AI workload.

A profile holds the thresholds and the stage-specific advice used by the
latency analysis. Memory problems are the same for every workload, so they
live in analysis.py. A profile only adds the things that differ:

    vision   camera frames at a fixed rate; deadline = one frame period
    (next)   llm: time to first token, tokens per second, KV-cache growth

Stage names are whatever the application passes to advhook_stage(). Stages
the profile does not know get generic advice, so custom pipelines still work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class LatencyProfile:
    name: str
    description: str
    # advice shown when a stage is the main reason frames are late
    stage_advice: Dict[str, str] = field(default_factory=dict)
    generic_stage_advice: str = (
        "Profile this stage on the target: measure its CPU time with and without load, "
        "then reduce its work per frame, or move it off the time-critical path."
    )
    contention_advice: str = ""
    late_start_advice: str = ""
    # thresholds
    min_frames: int = 30
    miss_warn_rate: float = 0.01  # share of frames over the deadline
    miss_crit_rate: float = 0.10
    contention_frac: float = 0.15  # a frame is "contended" if it waited this share of its time
    contention_min_share: float = 0.05  # share of contended frames that triggers the finding
    late_frac: float = 0.10  # p95 start delay as a share of the deadline
    creep_min_rel: float = 0.15  # median latency growth over the run
    creep_min_abs_ms: float = 0.5
    creep_min_r2: float = 0.7
    creep_min_window_min: float = 0.5
    creep_max_step_share: float = 0.6  # one jump above this share is a step, not a creep
    tight_p95_frac: float = 0.9  # p95 latency as a share of the deadline

    def advice_for_stage(self, stage: str) -> str:
        return self.stage_advice.get(stage, self.generic_stage_advice)


VISION = LatencyProfile(
    name="vision",
    description="Camera pipeline at a fixed frame rate (capture, preprocess, infer, act).",
    stage_advice={
        "capture": (
            "Frame capture is slow. Use zero-copy or DMA buffers instead of copying frames, "
            "request the camera's native pixel format to avoid conversion, add buffers to the "
            "capture queue, or lower the resolution or frame rate."
        ),
        "preprocess": (
            "Resize and normalize are slow. Do them with SIMD or on the accelerator, resize "
            "to the model's input size as early as possible (ideally in the camera or ISP), "
            "and run preprocessing as its own pipeline stage so it overlaps with inference."
        ),
        "infer": (
            "Inference is slow for this frame budget. Use a smaller or INT8-quantized model "
            "(see the 'fit --vision' command), lower the input resolution, run inference on "
            "every 2nd or 3rd frame and track objects in between, or move it to an accelerator."
        ),
        "act": (
            "The result handling is slow. Keep blocking I/O, logging and network calls out of "
            "the frame loop: hand results to another thread through a queue."
        ),
    },
    contention_advice=(
        "Other work is taking the CPU while the pipeline wants to run. Give the pipeline "
        "thread a higher fixed priority than background work (SCHED_FIFO), find the "
        "competing process with pidin (or hogs, if your image has it) and lower its priority or "
        "limit it, keep heavy jobs off the cores the pipeline uses, and if your QNX image "
        "supports adaptive partitioning, reserve the pipeline a guaranteed CPU share."
    ),
    late_start_advice=(
        "Frames begin later than scheduled, so the timer wake-up is being delayed. Raise the "
        "priority of the pipeline thread above background work, find higher-priority or busy "
        "processes with pidin, and check for long-running interrupt handlers or drivers."
    ),
)

@dataclass
class LlmProfile:
    """Thresholds for LLM-style request/response workloads (see llm.py)."""

    name: str
    description: str
    ttft_budget_ms: float = 2000.0  # time to first token, 95th percentile
    min_tps: float = 8.0  # decode speed, median, tokens per second
    min_requests: int = 20
    tps_drop_rel: float = 0.20  # decode speed lost between the first and last part of the run
    ttft_creep_rel: float = 0.25  # growth of prefill time per prompt token
    creep_min_r2: float = 0.7
    creep_max_step_share: float = 0.6
    kv_min_rel_growth: float = 0.25
    kv_min_r2: float = 0.9
    kv_min_requests_growth: int = 5  # the cache must grow in this many separate steps


LLM = LlmProfile(
    name="llm",
    description="Language-model server: time to first token, tokens per second, KV cache.",
)

PROFILES: Dict[str, object] = {"vision": VISION, "llm": LLM}


def get_profile(name: str):
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(f"unknown profile '{name}'. Available: {', '.join(PROFILES)}") from None


def profile_names() -> Tuple[str, ...]:
    return tuple(PROFILES)

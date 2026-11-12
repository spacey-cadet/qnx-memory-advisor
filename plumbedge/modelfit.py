"""Model-fit estimator: will this model fit in RAM, and what should change?

All numbers are estimates (roughly +/-15%). They are meant to rank options and
catch obvious misfits, not to replace measuring the real process, which the
memory advisor does at runtime.

    weights  = parameters x bits-per-weight / 8
    KV cache = 2 x layers x kv_heads x head_dim x context x bytes_per_element
    overhead = fixed 120 MB + 5% of weights (compute buffers, runtime)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

MIB = 1024 * 1024

# (name, approximate bits per weight). Keep best quality first.
QUANTS = [
    ("F16", 16.0),
    ("Q8_0", 8.5),
    ("Q6_K", 6.56),
    ("Q5_K_M", 5.69),
    ("Q4_K_M", 4.85),
    ("Q3_K_M", 3.91),
    ("Q2_K", 3.35),
]
QUALITY_FLOOR_BPW = 4.8  # below Q4_K_M, quality loss is noticeable


@dataclass(frozen=True)
class Model:
    name: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int
    max_ctx: int


MODELS: Dict[str, Model] = {
    m.name: m
    for m in [
        Model("qwen2.5-0.5b", 0.49, 24, 2, 64, 32768),
        Model("tinyllama-1.1b", 1.10, 22, 4, 64, 2048),
        Model("llama-3.2-1b", 1.24, 16, 8, 64, 131072),
        Model("llama-3.2-3b", 3.21, 28, 8, 128, 131072),
        Model("phi-3-mini-3.8b", 3.82, 32, 32, 96, 4096),
        Model("llama-3.1-8b", 8.03, 32, 8, 128, 131072),
    ]
}


def estimate(model: Model, bpw: float, ctx: int, kv_bits: int = 16) -> Dict[str, float]:
    weights = model.params_b * 1e9 * bpw / 8 / MIB
    kv = 2 * model.layers * model.kv_heads * model.head_dim * ctx * (kv_bits / 8) / MIB
    overhead = 120 + 0.05 * weights
    return {
        "weights_mb": weights,
        "kv_mb": kv,
        "overhead_mb": overhead,
        "total_mb": weights + kv + overhead,
    }


def _ctx_ladder(requested: int) -> List[int]:
    ladder, c = [], requested
    while c >= 512:
        ladder.append(c)
        c //= 2
    return ladder or [requested]


def advise(
    model: Model,
    ram_mb: float,
    os_reserve_mb: float = 400,
    ctx: int = 2048,
    headroom_pct: float = 10,
    kv_bits: int = 16,
) -> Dict:
    """Return the estimate table and a recommendation for this model and RAM."""
    budget = (ram_mb - os_reserve_mb) * (1 - headroom_pct / 100.0)
    ctx = min(ctx, model.max_ctx)
    table = []
    for q, bpw in QUANTS:
        e = estimate(model, bpw, ctx, kv_bits)
        table.append({"quant": q, "bpw": bpw, **e, "fits": e["total_mb"] <= budget})

    def total(q_bpw, c):
        return estimate(model, q_bpw, c, kv_bits)["total_mb"]

    good = [(q, b) for q, b in QUANTS if b >= QUALITY_FLOOR_BPW]
    low = [(q, b) for q, b in QUANTS if b < QUALITY_FLOOR_BPW]
    rec: Optional[Dict] = None

    # 1. keep the requested context, best quality that fits
    for q, b in good:
        if total(b, ctx) <= budget:
            rec = {"quant": q, "ctx": ctx, "note": ""}
            break
    # 2. shrink the context, keep quality
    if rec is None:
        for c in _ctx_ladder(ctx)[1:]:
            for q, b in good:
                if total(b, c) <= budget:
                    rec = {"quant": q, "ctx": c, "note": f"context reduced from {ctx}"}
                    break
            if rec:
                break
    # 3. accept lower quality
    if rec is None:
        for c in _ctx_ladder(ctx):
            for q, b in low:
                if total(b, c) <= budget:
                    rec = {
                        "quant": q,
                        "ctx": c,
                        "note": "quality loss is likely at this quantization",
                    }
                    break
            if rec:
                break

    smaller = None
    if rec is None:
        for m in sorted(MODELS.values(), key=lambda x: -x.params_b):
            if m.params_b < model.params_b and estimate(m, 4.85, min(ctx, m.max_ctx), kv_bits)[
                "total_mb"
            ] <= budget:
                smaller = m.name
                break

    if rec:
        rec["total_mb"] = total(dict(QUANTS)[rec["quant"]], rec["ctx"])
    return {
        "model": model.name,
        "ram_mb": ram_mb,
        "os_reserve_mb": os_reserve_mb,
        "headroom_pct": headroom_pct,
        "budget_mb": budget,
        "ctx": ctx,
        "table": table,
        "recommendation": rec,
        "smaller_model": smaller,
    }


def format_advice(a: Dict) -> str:
    lines = [
        f"Model fit: {a['model']} on {a['ram_mb']:.0f} MB RAM",
        f"  OS and other processes reserve {a['os_reserve_mb']:.0f} MB, keeping "
        f"{a['headroom_pct']:.0f}% headroom -> budget {a['budget_mb']:.0f} MB, context {a['ctx']}",
        "",
        f"  {'quant':<8}{'bits':>6}{'weights':>10}{'KV cache':>10}{'overhead':>10}{'total':>10}  fits?",
    ]
    for r in a["table"]:
        lines.append(
            f"  {r['quant']:<8}{r['bpw']:>6.2f}{r['weights_mb']:>9.0f}M{r['kv_mb']:>9.0f}M"
            f"{r['overhead_mb']:>9.0f}M{r['total_mb']:>9.0f}M  {'yes' if r['fits'] else 'NO'}"
        )
    lines.append("")
    rec = a["recommendation"]
    if rec:
        text = f"Recommendation: {rec['quant']} with context {rec['ctx']} (about {rec['total_mb']:.0f} MB)"
        if rec["note"]:
            text += f" - {rec['note']}"
        lines.append(text)
    elif a["smaller_model"]:
        lines.append(
            f"Recommendation: {a['model']} does not fit at any quantization. "
            f"Try {a['smaller_model']} at Q4_K_M instead."
        )
    else:
        lines.append(
            "Recommendation: nothing in the preset list fits. Free memory first or add RAM."
        )
    lines.append("(Estimates are roughly +/-15%. Verify against the running process.)")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# hardware profiles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Board:
    name: str
    ram_mb: int
    unified_accel: bool  # CPU and accelerator share one memory pool
    note: str


def _build_boards() -> Dict[str, Board]:
    out: Dict[str, Board] = {}

    def add(prefix: str, sizes: List[int], unified: bool, note: str) -> None:
        for gb in sizes:
            out[f"{prefix}-{gb}gb"] = Board(f"{prefix}-{gb}gb", gb * 1024, unified, note)

    add("pi5", [1, 2, 4, 8, 16], False,
        "Raspberry Pi 5. A QNX 8.0 BSP exists; the RAM sizes it supports are not "
        "documented on the BSP page, so check before buying.")
    add("imx8mp", [2, 4, 8], False,
        "NXP i.MX 8M Plus module. 8 GB is the chip's documented maximum, not "
        "necessarily a validated configuration.")
    add("orin-nano", [4, 8], True,
        "NVIDIA Jetson Orin Nano. GPU and CPU share this pool. Check that the "
        "board is supported by your QNX release before relying on it.")
    add("orin-nx", [8, 16], True,
        "NVIDIA Jetson Orin NX. GPU and CPU share this pool. Check that the "
        "board is supported by your QNX release before relying on it.")
    return out


BOARDS: Dict[str, Board] = _build_boards()


# --------------------------------------------------------------------------
# vision / sensor models (the realistic edge-AI workload)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionModel:
    name: str
    params_m: float  # millions of parameters
    act_mb_fp32: float  # rough peak activation memory per image at FP32
    input_desc: str


# Parameter counts are the published figures. Activation sizes are rough
# estimates (about +/-50%) and depend heavily on the runtime. Measure the real
# process before trusting them.
VISION_MODELS: Dict[str, VisionModel] = {
    m.name: m
    for m in [
        VisionModel("mobilenet-v1", 4.2, 5.0, "224x224 classification"),
        VisionModel("yolov8n", 3.2, 45.0, "640x640 object detection"),
        VisionModel("resnet50", 25.6, 12.0, "224x224 classification"),
    ]
}

PRECISIONS = [("FP32", 4), ("FP16", 2), ("INT8", 1)]
VISION_RUNTIME_MB = 50  # inference runtime, buffers, framework


def estimate_vision(model: VisionModel, bytes_per: int, batch: int) -> Dict[str, float]:
    weights = model.params_m * 1e6 * bytes_per / MIB
    acts = model.act_mb_fp32 * (bytes_per / 4.0) * batch
    return {
        "weights_mb": weights,
        "act_mb": acts,
        "runtime_mb": float(VISION_RUNTIME_MB),
        "total_mb": weights + acts + VISION_RUNTIME_MB,
    }


def advise_vision(
    model: VisionModel,
    ram_mb: float,
    os_reserve_mb: float = 400,
    batch: int = 1,
    headroom_pct: float = 10,
) -> Dict:
    budget = (ram_mb - os_reserve_mb) * (1 - headroom_pct / 100.0)
    table = []
    for q, b in PRECISIONS:
        e = estimate_vision(model, b, batch)
        table.append({"precision": q, "bytes": b, **e, "fits": e["total_mb"] <= budget})
    rec = None
    for row in table:  # best precision first
        if row["fits"]:
            rec = {"precision": row["precision"], "batch": batch, "total_mb": row["total_mb"]}
            break
    max_batch_int8 = 0
    if budget > 0:
        for bsz in range(1, 257):
            if estimate_vision(model, 1, bsz)["total_mb"] <= budget:
                max_batch_int8 = bsz
            else:
                break
    return {
        "model": model.name,
        "ram_mb": ram_mb,
        "os_reserve_mb": os_reserve_mb,
        "headroom_pct": headroom_pct,
        "budget_mb": budget,
        "batch": batch,
        "table": table,
        "recommendation": rec,
        "max_batch_int8": max_batch_int8,
    }


def format_vision_advice(a: Dict) -> str:
    lines = [
        f"Vision model fit: {a['model']} on {a['ram_mb']:.0f} MB RAM",
        f"  OS and other processes reserve {a['os_reserve_mb']:.0f} MB, keeping "
        f"{a['headroom_pct']:.0f}% headroom -> budget {a['budget_mb']:.0f} MB, batch {a['batch']}",
        "",
        f"  {'prec':<8}{'weights':>10}{'activations':>13}{'runtime':>10}{'total':>10}  fits?",
    ]
    for r in a["table"]:
        lines.append(
            f"  {r['precision']:<8}{r['weights_mb']:>9.0f}M{r['act_mb']:>12.0f}M"
            f"{r['runtime_mb']:>9.0f}M{r['total_mb']:>9.0f}M  {'yes' if r['fits'] else 'NO'}"
        )
    lines.append("")
    rec = a["recommendation"]
    if rec:
        lines.append(f"Recommendation: {rec['precision']} at batch {rec['batch']} (about {rec['total_mb']:.0f} MB)")
        if a["max_batch_int8"] > a["batch"]:
            lines.append(f"  INT8 would allow batches up to about {a['max_batch_int8']}.")
    elif a["max_batch_int8"] >= 1:
        lines.append(
            f"Recommendation: batch {a['batch']} does not fit. Use INT8 with batch "
            f"{a['max_batch_int8']} or less."
        )
    else:
        lines.append("Recommendation: does not fit even at INT8, batch 1. Free memory or use a larger board.")
    lines.append("(Activation sizes are rough, +/-50%. Measure the running process.)")
    return "\n".join(lines) + "\n"

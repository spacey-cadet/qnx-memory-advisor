"""Command line interface:  python -m plumbedge <command> ..."""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import List, Optional

from . import __version__
from .profiles import profile_names
from .analysis import SEVERITY_ORDER, explain_forecast, Thresholds, analyze, format_report, group_by_process, load_samples
from .generator import (
    LLM_SCENARIOS,
    VISION_SCENARIOS,
    generate_llm_rows,
    generate_rows,
    generate_vision_rows,
    write_jsonl,
)
from .modelfit import (
    BOARDS,
    MODELS,
    VISION_MODELS,
    Model,
    advise,
    advise_vision,
    format_advice,
    format_vision_advice,
)


def _cmd_generate(args) -> int:
    if args.scenario == "memory":
        rows = generate_rows(args.duration or 1800, args.interval, args.seed, args.sys_total_mb)
    elif args.scenario.startswith("llm-"):
        rows = generate_llm_rows(args.scenario[len("llm-"):], args.duration or 600, args.seed)
    else:
        rows = generate_vision_rows(
            args.scenario[len("vision-"):], args.duration or 120, args.fps, args.seed
        )
    if args.out == "-":
        write_jsonl(rows, sys.stdout)
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            write_jsonl(rows, f)
        print(f"wrote {len(rows)} samples to {args.out}", file=sys.stderr)
    return 0


def _pick_model(args) -> Optional[Model]:
    if args.params_b:
        needed = [args.layers, args.kv_heads, args.head_dim]
        if not all(needed):
            print("custom models need --params-b, --layers, --kv-heads and --head-dim", file=sys.stderr)
            return None
        return Model("custom", args.params_b, args.layers, args.kv_heads, args.head_dim, 1 << 30)
    if args.model not in MODELS:
        print(f"unknown model '{args.model}'. Run 'models' to list presets.", file=sys.stderr)
        return None
    return MODELS[args.model]


def _cmd_analyze(args) -> int:
    rows, bad = [], 0
    for path in args.file:
        r, b = load_samples(path)
        rows += r
        bad += b
    if not rows:
        print("no valid samples found", file=sys.stderr)
        return 2
    if bad:
        print(f"warning: skipped {bad} malformed lines", file=sys.stderr)
    cfg = Thresholds()
    llm_profile = None
    if args.ttft_budget_ms is not None or args.min_tps is not None:
        import dataclasses

        from .profiles import LLM

        changes = {}
        if args.ttft_budget_ms is not None:
            changes["ttft_budget_ms"] = args.ttft_budget_ms
        if args.min_tps is not None:
            changes["min_tps"] = args.min_tps
        llm_profile = dataclasses.replace(LLM, **changes)
    baseline = None
    if args.baseline:
        from .baseline import load_baseline

        try:
            baseline = load_baseline(args.baseline)
        except (OSError, ValueError) as e:
            print(f"cannot read baseline '{args.baseline}': {e}", file=sys.stderr)
            return 2
    report = analyze(rows, cfg, args.profile, llm_profile=llm_profile, baseline=baseline)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report, color=sys.stdout.isatty() and not args.no_color), end="")

    if args.model and not args.json:
        model = MODELS.get(args.model)
        if model is None:
            print(f"unknown model '{args.model}'", file=sys.stderr)
            return 2
        mem_rows = [r for r in rows if r.get("type") not in ("frame", "request")]
        regex = re.compile(args.infer_name or cfg.inference_regex, re.I)
        infer = [p for p in group_by_process(mem_rows) if regex.search(p.name)]
        s = report.summary
        if not infer or not s["sys_total_kb"]:
            print("\n(no inference process or system totals found; skipping model fit)")
        else:
            biggest = max(infer, key=lambda p: p.last["rss_kb"])
            used_kb = s["sys_total_kb"] - s["sys_free_kb"]
            others_mb = (used_kb - biggest.last["rss_kb"]) / 1024.0
            print()
            print(
                format_advice(
                    advise(model, s["sys_total_kb"] / 1024.0, others_mb, args.ctx, args.headroom_pct)
                ),
                end="",
            )

    if args.explain_forecast:
        print()
        print(explain_forecast(rows, cfg), end="")

    if args.fail_on:
        worst = min((SEVERITY_ORDER[f.severity] for f in report.findings), default=99)
        if worst <= SEVERITY_ORDER[args.fail_on]:
            return 1
    return 0


def _cmd_listen(args) -> int:
    """Receive JSON lines from the QNX agent over TCP and append them to a file."""
    import socket

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"listening on {args.host}:{args.port}, writing to {args.out} (Ctrl+C to stop)",
          file=sys.stderr)
    lines = 0
    try:
        conn, addr = srv.accept()
        print(f"agent connected from {addr[0]}", file=sys.stderr)
        with conn, conn.makefile("r", encoding="utf-8", errors="replace") as src, \
                open(args.out, "a", encoding="utf-8") as out:
            for line in src:
                if not line.endswith("\n"):
                    break  # partial last line from a dropped connection
                out.write(line)
                out.flush()
                lines += 1
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
    print(f"received {lines} lines", file=sys.stderr)
    return 0


def _cmd_baseline(args) -> int:
    """Record normal behaviour from a healthy run, for later anomaly detection."""
    from .baseline import build_baseline, save_baseline

    rows, bad = [], 0
    for path in args.file:
        r, b = load_samples(path)
        rows += r
        bad += b
    if bad:
        print(f"warning: skipped {bad} malformed lines", file=sys.stderr)
    mem = [r for r in rows if r.get("type") not in ("frame", "request")]
    if len({r["ts"] for r in mem}) < 12:
        print("need at least 12 samples (about 1 minute) from a healthy run", file=sys.stderr)
        return 2
    ignore = {n.strip() for n in args.ignore.split(",") if n.strip()}
    base = build_baseline(rows, ignore)
    save_baseline(base, args.out)
    print(f"baseline of {len(base['processes'])} processes from {base['samples']} "
          f"samples written to {args.out}", file=sys.stderr)
    return 0


def _cmd_fit(args) -> int:
    board = None
    if args.board:
        board = BOARDS.get(args.board)
        if board is None:
            print(f"unknown board '{args.board}'. Run 'boards' to list profiles.", file=sys.stderr)
            return 2
    ram_mb = args.ram_mb if args.ram_mb else (board.ram_mb if board else None)
    if not ram_mb:
        print("give --board or --ram-mb", file=sys.stderr)
        return 2

    if args.vision:
        vm = VISION_MODELS.get(args.vision)
        if vm is None:
            print(f"unknown vision model '{args.vision}'. Run 'models' to list presets.", file=sys.stderr)
            return 2
        print(format_vision_advice(advise_vision(vm, ram_mb, args.os_reserve_mb, args.batch, args.headroom_pct)), end="")
    else:
        model = _pick_model(args)
        if model is None:
            return 2
        advice = advise(model, ram_mb, args.os_reserve_mb, args.ctx, args.headroom_pct, args.kv_bits)
        print(format_advice(advice), end="")

    if board:
        print(f"\nBoard: {board.note}")
        if board.unified_accel:
            print("Memory is shared with the GPU/accelerator, so the OS reserve above should "
                  "include GPU buffers and display memory. Raise --os-reserve-mb accordingly.")
    elif args.vision:
        print("\nIf an accelerator (NPU/GPU) has its own memory, check that budget separately.")
    return 0


def _cmd_models(_args) -> int:
    print("Language models")
    print(f"{'name':<18}{'params':>8}{'layers':>8}{'kv heads':>10}{'head dim':>10}{'max ctx':>10}")
    for m in MODELS.values():
        print(f"{m.name:<18}{m.params_b:>7.2f}B{m.layers:>8}{m.kv_heads:>10}{m.head_dim:>10}{m.max_ctx:>10}")
    print("\nVision models (use with: fit --vision NAME)")
    print(f"{'name':<18}{'params':>8}  input")
    for v in VISION_MODELS.values():
        print(f"{v.name:<18}{v.params_m:>7.1f}M  {v.input_desc}")
    return 0


def _cmd_boards(_args) -> int:
    print(f"{'profile':<16}{'RAM':>8}  memory")
    for b in BOARDS.values():
        print(f"{b.name:<16}{b.ram_mb / 1024:>6.0f}GB  {'shared with GPU' if b.unified_accel else 'CPU RAM'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plumbedge", description="plumbedge: edge-AI runtime health advisor for QNX")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write fake memory samples (no QNX needed)")
    g.add_argument("--out", default="samples.jsonl", help="output file, or - for stdout")
    g.add_argument("--scenario", default="memory",
                   choices=["memory"] + [f"vision-{n}" for n in VISION_SCENARIOS]
                   + [f"llm-{n}" for n in LLM_SCENARIOS],
                   help="what to fake: the 7-process memory run, a camera pipeline or an LLM "
                        "server (default memory)")
    g.add_argument("--fps", type=float, default=30, help="frame rate for vision scenarios")
    g.add_argument("--duration", type=float, default=None,
                   help="seconds (default 1800 for memory, 120 for vision, 600 for llm)")
    g.add_argument("--interval", type=float, default=5, help="seconds between samples")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--sys-total-mb", type=int, default=2048)
    g.set_defaults(func=_cmd_generate)

    a = sub.add_parser("analyze", help="analyze JSON-lines files with memory and/or latency data (- for stdin)")
    a.add_argument("file", nargs="+", help="one or more files; memory and frame rows may be mixed")
    a.add_argument("--profile", choices=("auto",) + profile_names(), default="auto",
                   help="workload profile (default auto: frame rows use vision, request rows use llm)")
    a.add_argument("--ttft-budget-ms", type=float, help="llm profile: time-to-first-token budget (default 2000)")
    a.add_argument("--min-tps", type=float, help="llm profile: minimum decode speed in tokens/s (default 8)")
    a.add_argument("--json", action="store_true", help="machine-readable output")
    a.add_argument("--no-color", action="store_true")
    a.add_argument("--explain-forecast", action="store_true",
                   help="print why the memory-exhaustion forecast did or did not appear")
    a.add_argument("--fail-on", choices=["critical", "warning"], help="exit 1 if a finding this severe exists (for CI)")
    a.add_argument("--model", help="also run the model-fit advisor for this preset")
    a.add_argument("--ctx", type=int, default=2048, help="context length for --model")
    a.add_argument("--headroom-pct", type=float, default=10)
    a.add_argument("--infer-name", help="regex that identifies the inference process")
    a.add_argument("--baseline", help="baseline.json from the 'baseline' command; adds anomaly findings")
    a.set_defaults(func=_cmd_analyze)

    l = sub.add_parser("listen", help="receive samples from the QNX agent over TCP")
    l.add_argument("--host", default="0.0.0.0")
    l.add_argument("--port", type=int, default=9000)
    l.add_argument("--out", default="live.jsonl", help="file to append samples to")
    l.set_defaults(func=_cmd_listen)

    f = sub.add_parser("fit", help="estimate which quantization and context fit in RAM")
    f.add_argument("--ram-mb", type=float, help="total RAM (overrides --board)")
    f.add_argument("--board", help="hardware profile, e.g. pi5-4gb (see 'boards')")
    f.add_argument("--vision", help="vision model preset instead of an LLM, e.g. mobilenet-v1")
    f.add_argument("--batch", type=int, default=1, help="batch size for --vision")
    f.add_argument("--os-reserve-mb", type=float, default=400, help="RAM used by the OS and other processes")
    f.add_argument("--model", default="llama-3.2-1b")
    f.add_argument("--ctx", type=int, default=2048)
    f.add_argument("--headroom-pct", type=float, default=10)
    f.add_argument("--kv-bits", type=int, choices=[8, 16], default=16)
    f.add_argument("--params-b", type=float, help="custom model: parameters in billions")
    f.add_argument("--layers", type=int)
    f.add_argument("--kv-heads", type=int)
    f.add_argument("--head-dim", type=int)
    f.set_defaults(func=_cmd_fit)

    m = sub.add_parser("models", help="list built-in model presets")
    m.set_defaults(func=_cmd_models)

    b = sub.add_parser("boards", help="list built-in hardware profiles")
    b.set_defaults(func=_cmd_boards)

    bl = sub.add_parser("baseline", help="record normal behaviour from a healthy run")
    bl.add_argument("file", nargs="+", help="JSON-lines file(s) from a healthy run")
    bl.add_argument("--out", default="baseline.json")
    bl.add_argument("--ignore", default="",
                    help="comma-separated process names to exclude, e.g. ssh helpers")
    bl.set_defaults(func=_cmd_baseline)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env bash
# Builds vision_sim, cpu_hog and llm_sim on a Linux host and checks their output.
# Tests the logic (timing fields, drops, leak, exit behaviour), not QNX itself.
set -euo pipefail
cd "$(dirname "$0")/../.."

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
CFLAGS="-std=gnu99 -Wall -Wextra -O2 -pthread -Iagent/include"

gcc $CFLAGS -o "$work/vision_sim" workloads/vision_sim.c
gcc $CFLAGS -o "$work/cpu_hog" workloads/cpu_hog.c
gcc $CFLAGS -o "$work/llm_sim" workloads/llm_sim.c

# 1) healthy run: 50 fps for 2 s, light stages
"$work/vision_sim" -f 50 -t 2 -c 64 -p 1 -i 4 -a 0.2 -o "$work/ok.jsonl" 2> "$work/ok.err"

# 2) overload: inference (30 ms) is longer than the 20 ms frame period
"$work/vision_sim" -f 50 -t 2 -c 64 -p 1 -i 30 -a 0.2 -o "$work/over.jsonl" 2> "$work/over.err"

# 3) cpu_hog stops by itself
start=$(date +%s.%N)
"$work/cpu_hog" -t 1 -d 1 2> /dev/null
elapsed=$(python3 -c "import time,sys; print(time.time()-float(sys.argv[1]))" "$start")

# 4) llm_sim: cache never reset vs reset every 4 requests (small, fast settings)
"$work/llm_sim" -t 3 -g 50 -p 20 -n 4 -r 1 -d 5 -K 8 -o "$work/llm_grow.jsonl" 2> /dev/null
"$work/llm_sim" -t 3 -g 50 -p 20 -n 4 -r 1 -d 5 -K 8 -R 4 -o "$work/llm_reset.jsonl" 2> /dev/null

python3 - "$work" "$elapsed" <<'EOF'
import json, sys
work, elapsed = sys.argv[1], float(sys.argv[2])

def load(name):
    return [json.loads(l) for l in open(f"{work}/{name}")]

ok = load("ok.jsonl")
assert 80 <= len(ok) <= 100, f"expected ~100 frames, got {len(ok)}"
for r in ok:
    assert r["type"] == "frame" and r["name"] == "vision_sim", r
    assert list(r["stages"]) == ["capture", "preprocess", "infer", "act"], r["stages"]
    assert abs(r["deadline_ms"] - 20.0) < 0.01, r
    assert r["cpu_ms"] > 0 and r["late_ms"] >= 0, r
    # total includes the late start plus all stages (small overhead allowed)
    assert abs(r["total_ms"] - (r["late_ms"] + sum(r["stages"].values()))) < 1.0, r
    # light load on an idle machine: inference should take about 4 ms of CPU
    assert 3.5 <= r["stages"]["infer"] < 60, r
assert sum(r["dropped"] for r in ok) <= 5, "healthy run should hardly drop frames"
assert [r["frame"] for r in ok] == list(range(len(ok)))

over = load("over.jsonl")
dropped = sum(r["dropped"] for r in over)
assert dropped > 20, f"overloaded run should drop many frames, got {dropped}"
assert all(r["total_ms"] > 20.0 for r in over), "every frame should miss its deadline"
# each frame takes ~31 ms, so usually one slot is skipped; jitter can make it two
assert all(r["dropped"] <= 2 for r in over), {r["dropped"] for r in over}

assert 0.9 < elapsed < 3.0, f"cpu_hog -d 1 ran for {elapsed:.2f}s"
grow = load("llm_grow.jsonl")
assert len(grow) >= 20, f"expected many requests, got {len(grow)}"
for r in grow:
    assert r["type"] == "request" and r["name"] == "llm_sim", r
    assert r["output_tokens"] == 4 and 10 <= r["prompt_tokens"] <= 30, r
    # prefill is 1 ms of CPU per prompt token, so the first token takes at least that
    assert r["ttft_ms"] >= 0.9 * r["prompt_tokens"], r
    assert r["tps"] > 0 and r["kv_kb"] > 0, r
kv = [r["kv_kb"] for r in grow]
assert kv == sorted(kv) and kv[-1] > 5 * kv[0], "cache must keep growing without -R"
reset = [r["kv_kb"] for r in load("llm_reset.jsonl")]
assert any(b < a for a, b in zip(reset, reset[1:])), "cache must drop when -R is used"

print(f"workload host test: OK ({len(ok)} healthy frames, {dropped} dropped under overload)")
EOF

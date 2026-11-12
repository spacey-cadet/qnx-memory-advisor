# plumbedge

Edge-AI runtime health advisor for QNX 8.0: finds why an AI workload on an embedded
system runs out of memory, misses deadlines or slows down, and says what to change.

It watches memory on a QNX 8.0 target and tells developers **what to change**
before the system runs out: leaks, per-request growth in inference engines,
oversized stacks, fragmentation, spikes, missing limits, and a
time-to-exhaustion forecast. Workload profiles add the checks that matter for
each kind of AI workload: **vision** (frame deadlines, CPU contention, latency
creep) and **llm** (time to first token, tokens/s, KV cache growth). It also
estimates which model quantization and context length fit a given amount of RAM.

Status: host-side analysis works on synthetic data and on a real QNX 8.0 VM
(leak seen via free memory). The on-target agent (`agent/memagent.c`) is
written and logic-tested on a Linux host with stub QNX headers, but **has not
yet been run on QNX**. See "On-target agent" below for what to verify first.

## On-target agent (QNX 8.0)

`agent/memagent.c` samples system free memory and each process's private
memory and prints JSON lines (see "Input format").

Build on the Ubuntu host with the SDP environment loaded:

```
source ~/qnx800/qnxsdp-env.sh
qcc -Vgcc_ntox86_64 -Wall -O2 -o memagent agent/memagent.c -lsocket
scp memagent root@<VM IP>:/tmp/
```

Run inside the QNX VM, either piped over SSH (no networking code involved):

```
ssh root@<VM IP> '/tmp/memagent -i 5 -' > samples.jsonl
```

or over TCP: on the host run `python3 -m plumbedge listen --port 9000 --out live.jsonl`,
then in the VM `/tmp/memagent -i 5 <host IP> 9000`. Then analyze the file with
`python3 -m plumbedge analyze samples.jsonl`.

### Assumptions to verify on QNX (not yet confirmed on a real target)

The calls come from the QNX SDP 8.0 documentation, but have not been run here:

- `procmgr_value_notify_add(PROCMGR_VALUE_FREE_MEM / PROCMGR_VALUE_PRIVATE_MEM, ...)`
  plus `procmgr_value_current()` return **bytes**. The agent prints free memory
  from this call and from `/proc/vm/stats` at startup, so you can compare them.
- `/proc/vm/stats` and `/proc/<pid>/vmstat` are text lines of the form
  `key=0xHEX (human readable)`. The format is a guess from one documented
  example. Check with `cat /proc/vm/stats` and `cat /proc/1/vmstat`.
- `/proc/<pid>/exefile` returns the executable path. If not, the agent falls
  back to the name `pid<N>`.
- `sys/neutrino.h` and `SYSMGR_COID` are used for `MsgRegisterEvent()`.

Test the agent's logic on any Linux host (uses stub headers, no QNX needed):

```
bash agent/tests/run_host_test.sh
bash workloads/tests/run_host_test.sh   # vision_sim / cpu_hog / advhook.h
```

## Requirements

Python 3.9+ (tested on 3.13). No third-party packages.

## Quick start

Run from the project folder:

```
python3 -m plumbedge generate --out samples.jsonl
python3 -m plumbedge analyze samples.jsonl --model llama-3.2-1b
python3 -m plumbedge fit --ram-mb 2048 --model llama-3.1-8b
python3 -m plumbedge models
python3 -m plumbedge boards
python3 -m plumbedge fit --board pi5-4gb --vision mobilenet-v1
python3 -m plumbedge fit --board orin-nano-8gb --model llama-3.2-3b
python3 -m unittest discover -s tests
```

`fit` takes either `--board` (a hardware profile such as `pi5-2gb`,
`imx8mp-4gb`, `orin-nano-8gb`) or `--ram-mb`. Use `--vision` for vision models
(the realistic edge-AI workload) or `--model` for language models. The OS
reserve defaults to 400 MB, which is an assumption: replace it with the number
you measure on your QNX image (`--os-reserve-mb`).

Useful options: `analyze --json` for machine-readable output, and
`analyze --fail-on critical` to exit with code 1 in CI.

## Input format (what the QNX agent must send)

JSON lines, one object per process per sample:

```
{"ts":5.0,"pid":110,"name":"log_buffer_svc","rss_kb":25000,
 "heap_used_kb":24000,"heap_reserved_kb":26000,
 "stack_reserved_kb":256,"stack_peak_kb":80,"limit_kb":null,
 "sys_total_kb":2097152,"sys_free_kb":300000}
```

Required: `ts`, `pid`, `name`, `rss_kb`. Every other field is optional, and
checks that need a missing field are skipped. Start with the required four and
add metrics as you confirm what QNX 8.0 exposes.

## What it detects

| Finding | How |
|---|---|
| Leak / inference growth | Linear trend on the last 70% of samples; needs slope, R^2 and relative growth over thresholds, and not flattening |
| Oversized / nearly full stack | Reserved vs. peak stack |
| Fragmentation | Heap reserved vs. heap in use |
| Spikes | Peak far above median, but rare |
| No memory limit | Only flagged for leakers or processes using a big share of RAM |
| Low headroom, exhaustion forecast | Free-memory trend extrapolated to zero |

Thresholds live in `Thresholds` in `plumbedge/analysis.py`.

## Latency profiles (vision first)

Memory is only one reason an edge-AI pipeline misses its deadlines. The vision
profile watches a camera-style frame loop and explains *why* frames are late.

**1. Instrument the pipeline** (one header, no dependencies):

```c
#include "advhook.h"            /* agent/include/advhook.h */
advhook_t h;
advhook_init(&h, "my_pipeline", 33.3, stdout);   /* name, deadline in ms */
/* each frame: */
advhook_frame_begin(&h, frame, dropped, sched_ns);
capture();    advhook_stage(&h, "capture");
infer();      advhook_stage(&h, "infer");
advhook_frame_end(&h);          /* prints one JSON line */
```

**2. Try it without a real model.** `workloads/vision_sim.c` is a fake camera
pipeline with real CPU load and fault injection; `workloads/cpu_hog.c` steals CPU.

```
qcc -Vgcc_ntox86_64 -Wall -O2 -I agent/include -o vision_sim workloads/vision_sim.c
qcc -Vgcc_ntox86_64 -Wall -O2 -o cpu_hog workloads/cpu_hog.c
./vision_sim -f 30 -t 60 -o /tmp/frames.jsonl          # healthy
./cpu_hog -t 2 -d 40 &  ./vision_sim -f 30 -t 60 -o /tmp/frames.jsonl   # contention
./vision_sim -f 30 -t 120 -L 17 -D 6 -o /tmp/frames.jsonl  # leak + slowdown
```

**3. Analyze** (memory and frame files can be given together):

```
python -m plumbedge analyze samples.jsonl frames.jsonl --profile vision
python -m plumbedge generate --scenario vision-contention --out frames.jsonl   # no QNX needed
```

Scenarios: `vision-healthy`, `vision-contention`, `vision-leak`, `vision-slow-infer`.

Findings: `deadline_miss` (with the cause: waiting for the CPU, late start, or a
named slow stage), `cpu_contention`, `late_start`, `latency_creep` (with a
time-to-deadline forecast and a link to a memory leak in the same process),
`tight_budget`. Each missed frame is classified as: it used more CPU than the
whole budget (a slow stage), or it started late, or it waited for the CPU.

Notes: frame timestamps (`ts`) and memory timestamps come from different
clocks, so the two are linked by process name, not by time. Per-thread CPU time
(`CLOCK_THREAD_CPUTIME_ID`) is used to detect waiting; if the OS lacks it,
contention cannot be detected and only slow stages are reported. The
workloads were tested on Linux; run them on the QNX VM to confirm the numbers
there.

## LLM profile

For language-model servers the numbers that matter are different: time to the
first token, tokens per second, and the KV cache that grows with the context.

```c
#include "llmhook.h"            /* agent/include/llmhook.h */
llmhook_t h;  llmhook_init(&h, "my_llm", stdout);
llmhook_begin(&h, req_id, prompt_tokens);
/* ... process the prompt ... */   llmhook_first_token(&h);
/* ... generate the rest ... */    llmhook_end(&h, output_tokens, kv_cache_kb);
```

`workloads/llm_sim.c` is a fake LLM server with real CPU and memory behaviour
(`-R n` resets the cache every n requests; without it the cache grows, which is
the bug to find; `-D pct` slows decoding over time):

```
qcc -Vgcc_ntox86_64 -Wall -O2 -I agent/include -o llm_sim workloads/llm_sim.c
./llm_sim -t 300 -o /tmp/requests.jsonl
python -m plumbedge analyze samples.jsonl requests.jsonl --ttft-budget-ms 1500 --min-tps 10
python -m plumbedge generate --scenario llm-kv-growth --out requests.jsonl   # no QNX needed
```

Scenarios: `llm-healthy`, `llm-slow-prefill`, `llm-kv-growth`, `llm-slowdown`.
Findings: `slow_ttft` (with the longest prompt that still fits the budget),
`low_tps`, `tps_degradation` (linked to KV cache growth and memory leaks),
`ttft_creep`, `kv_growth`. Defaults are 2000 ms for the first token and
8 tokens/s; set them for your product with the two flags above.

Contention is not detected for LLM requests: inference uses several threads, so
per-thread CPU time cannot tell waiting from working.

## Why is there no exhaustion forecast?

`analyze --explain-forecast` prints the samples, the fitted slope and R² of each
window and the reason a forecast was or was not produced. The forecast tries the
last 70%, 40% and 20% of the run, so a leak that started late is still found; a
leak that was stopped before the end of the run correctly gives no forecast.

## Roadmap

1. Install QNX SDP 8.0, boot QEMU, run hello world. (done)
2. Find out which memory metrics QNX 8.0 really exposes. (done: `pidin info`
   free memory, per-process mappings; see the agent's interfaces)
3. Write the C agent. (written; run it on QNX and fix any API mismatches)
4. Replace the fake generator with the live stream (`analyze -` reads stdin).
5. Tighten the recommendation text to the exact QNX tools and APIs.
6. HTML dashboard, alerts, one-command QEMU launcher, tutorial, demo video.

## Honest limits

- Model-fit numbers are estimates (about +/-15%). Verify on the running process.
- The recommendations name generic techniques. They must be checked against the
  real QNX 8.0 tools before submission.
- Create the public hackathon repo only after checking the official rules for
  when the submission period starts.

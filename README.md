# plumbedge

**Tells you when an AI workload on QNX is slowly dying, why, and when it will fail.**

Edge-AI services on embedded systems rarely crash on day one. They leak a little
per request, slow down as memory gets tight, or miss deadlines when something
else wakes up. plumbedge samples a QNX 8.0 target with a small C agent, and a
host-side analyzer finds the problem, forecasts the time to memory exhaustion
and says what to change.

```
memagent (C, on the QNX target) -> JSON lines -> plumbedge analyze (host) -> findings + forecast + advice
```

plumbedge does not replace the QNX tools. It is the always-on first step that
says *that* a service is degrading, *which* process, and *roughly why*. For the
exact line of code or kernel event, use the QNX Memory Analysis tool
(librcheck) or the System Profiler. Those two are named in the advice below,
but see "Not verified" for what has and has not been run here.

What it checks: leaks, per-request growth in inference engines, spikes, missing
limits, deviation from a recorded healthy baseline, and a time-to-exhaustion
forecast. Workload profiles add the checks that matter for each kind of AI
workload: **vision** (frame deadlines, CPU contention, latency creep) and
**llm** (time to first token, tokens/s, KV cache growth). It also estimates
which model quantization and context length fit a given amount of RAM.

## Demo evidence (real QNX 8.0, x86_64 QEMU VM, 1 GB RAM)

One simulated LLM server, three runs, recorded on the VM and saved in
`examples/`. The server is a simulator (`workloads/llm_sim.c`): the CPU work and
memory behaviour are real, the model and its output are not.

| Run | What happened | plumbedge result |
|---|---|---|
| healthy | KV cache reset every 5 requests | no findings (info note only) |
| leak | cache never reset | leak flagged at about 78 MB/min, memory 10.7x its baseline maximum, exhaustion forecast of about 5 min |
| fixed | cache reset enabled again | no findings (info note only) |

Reports: `examples/healthy_report.txt`, `examples/leak_report.txt`,
`examples/fixed_report.txt`. The "fixed" run is the same workload started with
the cache reset enabled. It is not a live repair of the leaking process.

## Try it in 5 minutes (no QNX needed)

```
python3 -m plumbedge analyze examples/leak_mem.jsonl examples/req_leak.jsonl \
    --baseline examples/baseline.json --ttft-budget-ms 1500 --min-tps 10
python3 -m plumbedge analyze examples/fixed_mem.jsonl examples/req_fixed.jsonl \
    --baseline examples/baseline.json --ttft-budget-ms 1500 --min-tps 10
python3 -m unittest discover -s tests
```

## Requirements

Python 3.9+ (tested on 3.13). No third-party packages. Recording on a target
needs QNX SDP 8.0 and a QNX 8.0 system (a QEMU image from `mkqnximage` works).

## On-target agent (QNX 8.0)

`agent/memagent.c` samples system free memory and each process's private
memory and prints JSON lines (see "Input format"). Its `rss_kb` field carries
private memory, not resident set size.

Build on the host with the SDP environment loaded:

```
source ~/qnx800/qnxsdp-env.sh
qcc -Vgcc_ntox86_64 -Wall -O2 -o memagent agent/memagent.c -lsocket
scp memagent root@<VM IP>:/tmp/
```

If the VM came from `mkqnximage --type=qemu`, it sits on the host's `virbr0`
bridge, not behind a port forward. Get its address with `ifconfig` at the VM
console (for example `192.168.122.x`) and use that address with `ssh` and `scp`.

Run it piped over SSH (no networking code involved). `-n` makes the agent stop by
itself after that many samples, so no line is cut off by killing the connection:

```
ssh root@<VM IP> '/tmp/memagent -i 5 -n 50 -' > samples.jsonl
```

or over TCP: on the host run `python3 -m plumbedge listen --port 9000 --out live.jsonl`,
then in the VM `/tmp/memagent -i 5 <host IP> 9000`. Then analyze the file with
`python3 -m plumbedge analyze samples.jsonl`.

### Verified on QNX 8.0 (x86_64 QEMU VM, 1 GB, December 2026)

- The agent builds with `qcc` and runs on the VM. It sampled about 21 processes
  every 5 s for several minutes at a time.
- Free memory from `procmgr_value_current()` equals the `pages_free` figure from
  `/proc/vm/stats` at startup, and total memory matches the VM size.
- `/proc/vm/stats` and `/proc/<pid>/vmstat` are `key=value` lines. Most values
  look like `0xHEX (human readable)`; a few are plain decimals. The page size is
  4 KB.
- `/proc/<pid>/exefile` returns process names (no `pid<N>` fallbacks were seen).
- The leak, forecast and baseline findings in "Demo evidence" come from this VM.
- A memory limit set with `ulimit -d 150000` in the shell that starts the
  workload made the leaking `llm_sim` fail an allocation and stop ("out of
  memory", 15 requests served instead of about 39), while system free memory
  stayed high (about 859 MB). The simulator exits on a failed allocation; other
  services may behave differently.
- `tracelogger` from the SDK copies to the VM and prints its usage text there.

### Not verified

- Which source supplied each process's number (the `procmgr_value` private-memory
  call or the `/proc/<pid>/vmstat` fallback). Both are coded; the output was
  plausible, but this was not checked separately.
- The `MsgRegisterEvent` / `SYSMGR_COID` fallback path in `init_free_mem()`. The
  agent samples correctly, but I did not show whether that path is used.
- `vision_sim`, `cpu_hog` and per-thread CPU time (`CLOCK_THREAD_CPUTIME_ID`) on
  QNX. The vision profile was tested on generated data and on Linux only.
- Recording a kernel trace with `tracelogger`, and running the Memory Analysis
  tool (`librcheck`). Both ship with the SDK and the advice names them, but
  neither has been run end to end here.
- Heap, stack and fragmentation checks. The agent does not report those fields,
  so they are skipped on real data.
- The exhaustion forecast has not been compared with an actual out-of-memory
  failure. It is a straight-line fit of free memory.

Test the agent's logic on any Linux host (uses stub headers, no QNX needed):

```
bash agent/tests/run_host_test.sh
bash workloads/tests/run_host_test.sh   # vision_sim / cpu_hog / advhook.h
```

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

## Input format (what the QNX agent sends)

JSON lines, one object per process per sample:

```
{"ts":5.0,"pid":110,"name":"log_buffer_svc","rss_kb":25000,
 "heap_used_kb":24000,"heap_reserved_kb":26000,
 "stack_reserved_kb":256,"stack_peak_kb":80,"limit_kb":null,
 "sys_total_kb":2097152,"sys_free_kb":300000}
```

Required: `ts`, `pid`, `name`, `rss_kb`. Every other field is optional, and
checks that need a missing field are skipped. The current agent sends only
`ts`, `pid`, `name`, `rss_kb`, `sys_total_kb` and `sys_free_kb`.

## What it detects

| Finding | How |
|---|---|
| Leak / inference growth | Linear trend on the last 70% of samples (single-sample spikes removed first); needs slope, R^2 and relative growth over thresholds, and not flattening |
| Oversized / nearly full stack | Reserved vs. peak stack (needs agent fields not sent yet) |
| Fragmentation | Heap reserved vs. heap in use (needs agent fields not sent yet) |
| Spikes | Peak far above median, but rare |
| No memory limit | Only flagged for leakers or processes using a big share of RAM; processes that exited during the run are skipped |
| Low headroom, exhaustion forecast | Free-memory trend extrapolated to zero |

Thresholds live in `Thresholds` in `plumbedge/analysis.py`.

## Anomaly detection against a baseline

Record a healthy run, then compare later runs against it:

```
python3 -m plumbedge baseline examples/healthy_mem.jsonl --out baseline.json
python3 -m plumbedge analyze run.jsonl --baseline baseline.json
```

Findings: `new_process`, `missing_process`, `memory_deviation` (recent memory
well above the baseline maximum). Processes are matched by name, because pids
change on restart. The kernel, `memagent` and ssh sessions are ignored by
default, and `--ignore a,b` on `baseline` adds more. This is runtime anomaly
detection for AI workloads. It is not an intrusion detector.

## Reproduce the recordings

On the VM, `llm_sim` needs a small cache per token. The default (`-K 112`) adds
about 28 MB per request and would exhaust a 1 GB VM in about two minutes, so the
recordings use `-K 20`.

```
qcc -Vgcc_ntox86_64 -Wall -O2 -I agent/include -o llm_sim workloads/llm_sim.c -lm
scp llm_sim root@<VM IP>:/tmp/

# healthy (cache reset every 5 requests); build the baseline from this
ssh root@<VM IP> '/tmp/llm_sim -t 150 -K 20 -R 5 -o /tmp/req_healthy.jsonl >/dev/null 2>&1 &'
ssh root@<VM IP> '/tmp/memagent -i 5 -n 30 -' > healthy_mem.jsonl
scp root@<VM IP>:/tmp/req_healthy.jsonl .

# leak (no reset); start the workload longer than the agent records
ssh root@<VM IP> '/tmp/llm_sim -t 270 -K 20 -o /tmp/req_leak.jsonl >/dev/null 2>&1 &'
ssh root@<VM IP> '/tmp/memagent -i 5 -n 50 -' > leak_mem.jsonl
scp root@<VM IP>:/tmp/req_leak.jsonl .
```

Make sure no earlier `llm_sim` is still running before each run (`slay llm_sim`
on the VM); a leftover process contaminates the recording and the baseline.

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
python3 -m plumbedge analyze samples.jsonl frames.jsonl --profile vision
python3 -m plumbedge generate --scenario vision-contention --out frames.jsonl   # no QNX needed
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
contention cannot be detected and only slow stages are reported. The vision
workloads were tested on Linux and on generated data, not yet on QNX.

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
the bug to find; `-D pct` slows decoding over time; `-K kb` sets the cache per
token). It has been built and run on the QNX 8.0 VM (see "Reproduce the
recordings"):

```
qcc -Vgcc_ntox86_64 -Wall -O2 -I agent/include -o llm_sim workloads/llm_sim.c -lm
./llm_sim -t 300 -K 20 -o /tmp/requests.jsonl
python3 -m plumbedge analyze samples.jsonl requests.jsonl --ttft-budget-ms 1500 --min-tps 10
python3 -m plumbedge generate --scenario llm-kv-growth --out requests.jsonl   # no QNX needed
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
Trend windows skip the first 30% of a run as warm-up, so the "rose from X to Y"
figure in a finding starts partway into the run, not at process start.

## Roadmap

1. Install QNX SDP 8.0, boot QEMU, run hello world. (done)
2. Find out which memory metrics QNX 8.0 really exposes. (done: `/proc/vm/stats`,
   `/proc/<pid>/vmstat`, `procmgr_value_*`)
3. Write the C agent and run it on QNX. (done on an x86_64 VM)
4. Record healthy, leak and fixed runs on QNX. (done, see `examples/`)
5. Tighten the recommendation text to QNX tools and APIs. (in progress: the
   memory-limit advice is tested; the Memory Analysis and tracelogger advice is
   from the SDK documentation)
6. Vision workloads on QNX, heap and stack metrics in the agent.
7. HTML dashboard, one-command QEMU launcher, tutorial, demo video.

## Honest limits

- Model-fit numbers are estimates (about +/-15%). Verify on the running process.
- The demo workload is a simulator. The timing and memory behaviour are real;
  there is no actual model.
- Recordings come from one x86_64 QEMU VM with 1 GB of RAM. Nothing here has been
  run on real hardware or an aarch64 target.
- The recommendations name techniques that are generic or come from the QNX
  documentation. Only the memory-limit advice has been tested on the VM.
- The exhaustion forecast is a straight-line fit and has not been checked against
  an actual out-of-memory failure.
- Create the public hackathon repo only after checking the official rules for
  when the submission period starts.
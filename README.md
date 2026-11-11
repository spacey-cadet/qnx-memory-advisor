# QNX Edge-AI Memory Advisor

Watches memory on a QNX 8.0 target running AI workloads and tells developers
**what to change** before the system runs out: leaks, per-request growth in
inference engines, oversized stacks, fragmentation, spikes, missing limits,
and a time-to-exhaustion forecast. It also estimates which model quantization
and context length fit a given amount of RAM.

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

or over TCP: on the host run `python3 -m memadvisor listen --port 9000 --out live.jsonl`,
then in the VM `/tmp/memagent -i 5 <host IP> 9000`. Then analyze the file with
`python3 -m memadvisor analyze samples.jsonl`.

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
```

## Requirements

Python 3.9+ (tested on 3.13). No third-party packages.

## Quick start

Run from the project folder:

```
python3 -m memadvisor generate --out samples.jsonl
python3 -m memadvisor analyze samples.jsonl --model llama-3.2-1b
python3 -m memadvisor fit --ram-mb 2048 --model llama-3.1-8b
python3 -m memadvisor models
python3 -m memadvisor boards
python3 -m memadvisor fit --board pi5-4gb --vision mobilenet-v1
python3 -m memadvisor fit --board orin-nano-8gb --model llama-3.2-3b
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

Thresholds live in `Thresholds` in `memadvisor/analysis.py`.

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

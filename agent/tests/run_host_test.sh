#!/usr/bin/env bash
# Builds memagent on a Linux host against stub QNX headers and runs it on a
# fake /proc tree, then checks the JSON it produces.
# This tests the agent's LOGIC (parsing, JSON, loop). It does not test the real
# QNX APIs: that has to be done inside the QNX VM.
set -euo pipefail
cd "$(dirname "$0")"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

gcc -std=gnu99 -Wall -Wextra -O2 -Istubs -o "$work/memagent" ../memagent.c stubs/stub_procmgr.c

root="$work/proc"
mkdir -p "$root/vm" "$root/1" "$root/120" "$root/999" "$root/notapid"
# format guess: key=0xHEX (human readable); includes a decoy key
cat > "$root/vm/stats" <<'EOF'
vm_aspace=0x15 (21)
page_count_extra=0xdead (decoy)
page_count=0xffc00 (4092.000MB)
pages_free=0x4b000 (300.000MB)
EOF
echo "/proc/boot/procnto-smp-instr" > "$root/1/exefile"
echo 'as_stats.anon_rsv=0xa5 (660.000kB)' > "$root/1/vmstat"
printf '/tmp/infer "engine"\n' > "$root/120/exefile"
echo 'as_stats.anon_rsv=0x10 (64.000kB)' > "$root/120/vmstat"
# pid 999: no exefile (name falls back to pid999); procmgr lookup fails in the
# stub so the vmstat fallback is used
echo 'as_stats.anon_rsv=0x100 (1.000MB)' > "$root/999/vmstat"

MEMAGENT_PROC_ROOT="$root" "$work/memagent" -i 0.2 -n 3 - > "$work/out.jsonl" 2> "$work/err.txt"

python3 - "$work/out.jsonl" "$work/err.txt" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
err = open(sys.argv[2]).read()
assert len(rows) == 9, f"expected 9 rows (3 samples x 3 processes), got {len(rows)}"
by = {}
for r in rows:
    by.setdefault(r["pid"], []).append(r)
assert set(by) == {1, 120, 999}, set(by)
# procmgr path: pid N -> N MB
assert all(r["rss_kb"] == 1 * 1024 for r in by[1]), by[1]
assert all(r["rss_kb"] == 120 * 1024 for r in by[120]), by[120]
# fallback path: anon_rsv 0x100 pages x 4 KB = 1024 KB
assert all(r["rss_kb"] == 1024 for r in by[999]), by[999]
assert by[1][0]["name"] == "procnto-smp-instr", by[1][0]
assert by[120][0]["name"] == "infer _engine_", by[120][0]       # quote -> _, space kept
assert by[999][0]["name"] == "pid999", by[999][0]
# page_count 0xffc00 pages x 4 KB, decoy key ignored
assert all(r["sys_total_kb"] == 0xffc00 * 4 for r in rows), rows[0]
# free comes from the procmgr stub, which drops 1 MB per read. The startup
# diagnostic read takes 800 MB, so the three samples see 799, 798, 797 MB.
frees = sorted({r["sys_free_kb"] for r in rows}, reverse=True)
assert frees == [799 * 1024, 798 * 1024, 797 * 1024], frees
# every row in one sample shares the same free value
for t in {r["ts"] for r in rows}:
    assert len({r["sys_free_kb"] for r in rows if r["ts"] == t}) == 1
ts = sorted({r["ts"] for r in rows})
assert len(ts) == 3 and ts[0] == 0.0 and ts[1] > 0, ts
assert "free via procmgr" in err, err
print("agent host test: OK (%d rows)" % len(rows))
EOF

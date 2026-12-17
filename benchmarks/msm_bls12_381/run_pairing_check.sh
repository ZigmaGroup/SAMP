#!/bin/sh
# Run the pairing-check benchmark (one thread unless RAYON_NUM_THREADS is set) and wrap its JSON with the
# machine model and the load average before and after the run.
# Usage: ./run_pairing_check.sh OUT.json [--reps N] [--warmup N]
set -eu
out="$1"; shift
here="$(cd "$(dirname "$0")" && pwd)"
bin="$here/target/release/pairing_check"
[ -x "$bin" ] || { echo "build first: cargo build --release --offline --bin pairing_check" >&2; exit 1; }
tmp="$(mktemp)"
model="$(sysctl -n hw.model 2>/dev/null || uname -m)"
cpu="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -p)"
ncpu="$(sysctl -n hw.ncpu 2>/dev/null || getconf _NPROCESSORS_ONLN)"
mem="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
rustc_v="$(rustc --version 2>/dev/null || "${CARGO_HOME:-$HOME/.cargo}/bin/rustc" --version 2>/dev/null || echo unknown)"
load_before="$(sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg)"
started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}" "$bin" "$@" > "$tmp"
finished="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
load_after="$(sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg)"
python3 - "$tmp" "$out" "$model" "$cpu" "$ncpu" "$mem" "$rustc_v" "$load_before" "$load_after" "$started" "$finished" <<'EOF'
import json, sys
src, out, model, cpu, ncpu, mem, rustc, lb, la, t0, t1 = sys.argv[1:]
res = json.load(open(src))
res["rustc"] = rustc
res["machine"] = {"model": model, "cpu": cpu, "logical_cpus": int(ncpu), "memory_bytes": int(mem)}
res["load_average_1_5_15"] = {"before": lb.strip("{} ").split(), "after": la.strip("{} ").split()}
res["started_utc"], res["finished_utc"] = t0, t1
json.dump(res, open(out, "w"), indent=1)
EOF
rm -f "$tmp"
python3 -c "import json,sys; r=json.load(open(sys.argv[1])); print({k: (r[k]['median_ms'], r[k]['runs']) for k in ('single_pairing','groth16_3pair_product','gm17_3pair_plus_2pair','amine_sect3_3pair_g2mul_hash')}, r['load_average_1_5_15'])" "$out"

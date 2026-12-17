#!/bin/bash
# Per-program device profile summary of a SGLANG_NEURON_PROFILE_RANKS run (device mode "model": one execution of each
# program). Lists the profile tree, pairs each .ntff with the .neff of the same stem, and prints each pair's
# summary-json headline (total time, engine shares, matmuls), largest first. Usage: profile_programs.sh <profile dir>
set -uo pipefail
DIR=$1
PROF=neuron-explorer; command -v "$PROF" >/dev/null || PROF=neuron-profile
echo "PROFILE cli: $PROF; tree of $DIR (largest 30 files):"
find "$DIR" -type f -printf '%s %p\n' 2>/dev/null | sort -rn | head -30 | awk '{printf "  %8.1f MB  %s\n", $1/1e6, $2}'
OUT=/tmp/prof_summaries; mkdir -p "$OUT"
echo "PROFILE ntff files: $(find "$DIR" -name '*.ntff' | wc -l), neff files: $(find "$DIR" -name '*.neff' | wc -l)"
find "$DIR" -name '*.ntff' | sed -n '1,20p'
find "$DIR" -name '*.ntff' | while read -r ntff; do
  stem=$(basename "$ntff" .ntff); stem=${stem%%_rank_*}
  # the runtime names a profiled program's pair <id>_vnc_<n>.ntff and neff_<id>_vnc_<n>.neff
  neff=$(find "$DIR" \( -name "${stem}.neff" -o -name "neff_${stem}.neff" \) | head -1)
  # a session's profile (profile_nc_<n>_session_<m>.ntff) beside the NEFFs it ran: the largest NEFF that is not a
  # barrier is the program under test
  [ -z "$neff" ] && neff=$(find "$DIR" -name '*.neff' ! -name 'barrier*' -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2)
  [ -z "$neff" ] && { echo "PROFILE $stem: no neff"; continue; }
  echo "PROFILE pair: $(basename "$neff") + $(basename "$ntff") ($(wc -c < "$ntff") bytes)"
  timeout 3000 "$PROF" view -n "$neff" -s "$ntff" --output-format summary-json > "$OUT/$stem.json" 2> "$OUT/$stem.err" || \
    { echo "PROFILE $stem: view failed:"; tail -5 "$OUT/$stem.err"; }
  [ -n "${SUMMARY_TEXT:-}" ] && timeout 3000 "$PROF" view -n "$neff" -s "$ntff" --output-format summary-text 2>&1 | \
    grep -E "time|percent|count|bytes|flops|mfu" | head -80 | sed "s/^/SUMMARY $stem: /"
done
python3 - "$OUT" <<'PY'
import glob, json, os, sys
rows = []
for f in glob.glob(os.path.join(sys.argv[1], "*.json")):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    node = next(iter(d.values())) if isinstance(d, dict) and len(d) == 1 and isinstance(next(iter(d.values())), dict) else d
    g = lambda *ks: next((node[k] for k in ks if k in node), None)
    rows.append((g("total_time", "total_time_us", "duration") or 0, os.path.basename(f)[:-5], node))
for total, stem, node in sorted(rows, key=lambda r: -float(r[0] or 0)):
    keys = [k for k in node if k.endswith("_active_time_percent") or k in ("matmul_instruction_count", "mfu_estimated_percent",
            "dma_transfer_total_bytes", "hbm_read_bytes", "hbm_write_bytes")]
    print(f"PROFILE {stem}: total {total} " + " ".join(f"{k}={node[k]}" for k in sorted(keys)))
PY

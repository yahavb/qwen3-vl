#!/bin/bash
# moe_decode_bench.py at MOEDEC_TOKENS (default 1) under the device profile, then the instruction timeline of the
# MOEDEC_KERNELS kernel's one-layer graph (scripts/pq_timeline.py). Run as the bench job's BENCH_CMD.
set -uo pipefail
export MOEDEC_TOKENS=${MOEDEC_TOKENS:-1} MOEDEC_LAYERS=${MOEDEC_LAYERS:-8} MOEDEC_PROFILE_DIR=/tmp/mdp
python3 scripts/moe_decode_bench.py
for P in /tmp/mdp/*; do
  echo "PQT profile $P"
  NTFF=$(find "$P" -name '*.ntff' -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2)
  NEFF=$(find "$P" -name '*.neff' ! -name 'barrier*' -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2)
  OUT=/tmp/pq_$(basename "$P")
  timeout 900 neuron-explorer view -n "$NEFF" -s "$NTFF" --output-format parquet --output-file "$OUT" \
    --ignore-instruction-hierarchy --ignore-event-trace > "$OUT.log" 2>&1 &
  PQ=$!
  for i in $(seq 1 170); do
    sleep 5
    [ -f "$OUT/Instruction.parquet" ] && python3 -c "import pyarrow.parquet as p; assert p.read_table('$OUT/Instruction.parquet').num_rows > 0" 2>/dev/null && break
    kill -0 $PQ 2>/dev/null || break
  done
  sleep 20; kill $PQ 2>/dev/null || true
  python3 scripts/pq_timeline.py "$OUT" || tail -5 "$OUT.log"
done

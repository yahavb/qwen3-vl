#!/bin/bash
# NEFF+NTFF under $1 -> parquet in $2, then one layer's per-core timeline (a1_tl.py)
set -u
P=$1; OUT=$2
NTFF=$(find $P -name '*.ntff' -printf '%s %p\n' | sort -rn | head -1 | cut -d' ' -f2)
for NEFF in $(find $P ${3:-} -name '*.neff' -printf '%s %p\n' | sort -rn | head -8 | cut -d' ' -f2); do
  rm -rf $OUT; echo "PQ try $NEFF + $NTFF"
  timeout 1200 neuron-explorer view -n "$NEFF" -s "$NTFF" --output-format parquet --output-file $OUT \
    --ignore-instruction-hierarchy > $OUT.log 2>&1 &
  pid=$!
  for _ in $(seq 1 600); do
    sleep 2
    grep -qE "NEFF/NTFF mismatch|exited with an error" $OUT.log && break
    [ -f $OUT/Instruction.parquet ] && python3 -c "import pyarrow.parquet as p; assert p.read_table('$OUT/Instruction.parquet').num_rows > 0" 2>/dev/null && { sleep 5; break; }
    kill -0 $pid 2>/dev/null || break
  done
  kill $pid 2>/dev/null
  grep -q "NEFF/NTFF mismatch" $OUT.log && { echo "PQ mismatch"; continue; }
  [ -f $OUT/Instruction.parquet ] && break
  tail -3 $OUT.log
done

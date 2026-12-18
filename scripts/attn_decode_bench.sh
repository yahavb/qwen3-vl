#!/bin/bash
# attn_decode_bench.py once per variant (each its own process: the switches are read at trace time), then every
# variant's 1-layer output against the first one's. Run as the bench job's BENCH_CMD.
#   ATTNDEC_VARIANTS="ctl:;nosplit:QWEN3_VL_MOE_ATTN_NOSPLIT=1"  (name:K=V,K=V;...)
set -uo pipefail
# the serving job's decode attention switches (qwen3-vl-30b-a3b-sglang-trn3-vision-job.yaml)
export QWEN3_VL_MOE_ATTN_FUSED_NORM=1 QWEN3_VL_MOE_GAMMA_BF16=1 QWEN3_VL_MOE_ATTN_QKV_ICOL=1 \
  QWEN3_VL_MOE_NORM_DMA_LOAD=1 QWEN3_VL_MOE_ATTN_PE_KT=1 QWEN3_VL_MOE_ATTN_HWDGE=1
first=""
IFS=';' read -ra VS <<< "${ATTNDEC_VARIANTS:-ctl:}"
for V in "${VS[@]}"; do
  name=${V%%:*}; kv=${V#*:}
  echo "ATTNDEC variant $name: ${kv:-production switches}"
  ( IFS=','; for p in $kv; do export "$p"; done
    # each variant its own compile caches: a cached graph is keyed without the env switches
    export TORCH_NEURONX_NEFF_CACHE_DIR=/tmp/attndec_cache/$name/neff TORCH_NEURONX_HLO_CACHE_DIR=/tmp/attndec_cache/$name/hlo \
      NKI_COMPILE_CACHE_URL=/tmp/attndec_cache/$name/nki
    ATTNDEC_VARIANT=$name ATTNDEC_OUT=/tmp/attndec_$name.pt timeout 2400 python3 scripts/attn_decode_bench.py \
      2>&1 | if [ -n "${ATTNDEC_RAW:-}" ]; then grep -vE "^\s*$|FakeTensor" | tail -${ATTNDEC_RAW}; else grep -E "ATTNDEC|KMM attention (prior|K load|one-exchange|qkv sendrecv)|Error|error:"; fi ) || echo "ATTNDEC $name EXIT $?"
  if [ -z "$first" ]; then first=$name; else
    python3 scripts/attn_decode_bench.py compare /tmp/attndec_$first.pt /tmp/attndec_$name.pt || true; fi
done
echo "════════ ATTNDEC DONE ════════"

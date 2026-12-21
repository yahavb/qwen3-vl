#!/bin/bash
# 1-row headsplit attention slope bench, variants interleaved over ROUNDS; each variant its own compile cache.
#   A1_VARIANTS="ctl:;new:QWEN3_VL_MOE_X=1"  ROUNDS=2  A1_TAG=run1
set -uo pipefail
cd /tmp/w/a1q
export QWEN3_VL_MOE_ATTN_FUSED_NORM=1 QWEN3_VL_MOE_GAMMA_BF16=1 QWEN3_VL_MOE_ATTN_QKV_ICOL=1 \
  QWEN3_VL_MOE_NORM_DMA_LOAD=1 QWEN3_VL_MOE_ATTN_PE_KT=7 QWEN3_VL_MOE_ATTN_HWDGE=1 QWEN3_VL_MOE_ATTN_BSHARD=6 \
  QWEN3_VL_MOE_ATTN_ONEXCHG=1 QWEN3_VL_MOE_ATTN_BLKPRE=1 QWEN3_VL_MOE_ATTN_HEADSPLIT=1 ATTNDEC_HEADSPLIT=1 \
  ATTNDEC_TOKENS=${ATTNDEC_TOKENS:-1} ATTNDEC_LAYERS=${ATTNDEC_LAYERS:-4,8} ATTNDEC_WINDOW=${ATTNDEC_WINDOW:-50} \
  ATTNDEC_WINDOWS=${ATTNDEC_WINDOWS:-21}
TAG=${A1_TAG:-run}
first=""
IFS=';' read -ra VS <<< "${A1_VARIANTS:-ctl:}"
for r in $(seq 1 ${ROUNDS:-1}); do
for V in "${VS[@]}"; do
  name=${V%%:*}; kv=${V#*:}
  echo "A1 round $r variant $name: ${kv:-production switches}"
  ( IFS=','; for p in $kv; do export "$p"; done
    C=/cache/a1/cc/${A1_CC:-x}/$name
    export TORCH_NEURONX_NEFF_CACHE_DIR=$C/neff TORCH_NEURONX_HLO_CACHE_DIR=$C/hlo NKI_COMPILE_CACHE_URL=$C/nki
    ATTNDEC_VARIANT=$name ATTNDEC_OUT=/cache/a1/out_${TAG}_${name}_r$r.pt timeout 2400 python3 scripts/attn_decode_bench.py \
      > /cache/a1/log_${TAG}_${name}_r$r.txt 2>&1
    echo "exit $?" >> /cache/a1/log_${TAG}_${name}_r$r.txt
    grep -E "ATTNDEC|KMM attention|Error|error:" /cache/a1/log_${TAG}_${name}_r$r.txt | grep -v FakeTensor | tail -${A1_TAIL:-14} )
  if [ -z "$first" ]; then first=$name; fi
  python3 scripts/attn_decode_bench.py compare /cache/a1/out_${TAG}_${first}_r1.pt /cache/a1/out_${TAG}_${name}_r$r.pt || true
  sha256sum /cache/a1/out_${TAG}_${name}_r$r.pt
done
done
echo "A1 DONE"

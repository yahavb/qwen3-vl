#!/bin/bash
set -uo pipefail
export PYTHONUNBUFFERED="1"
export SGLANG_PLATFORM="neuron"
export NEURON_SKIP_EFA_AFFINITY="1"
export NEURON_LOGICAL_NC_CONFIG="2"
export HF_HOME="/cache/hf"
export MODEL_ID="Qwen/Qwen3-VL-30B-A3B-Instruct"
export SERVED_NAME="Qwen3-VL-30B-A3B"
export TP_DEGREE="16"
export EP_DEGREE="1"
export CONTEXT_LENGTH="32768"
export CHUNK="2048"
export MAX_RUNNING="13"
export MAX_TOTAL_TOKENS="32768"
export MEM_FRACTION="0.8"
export EXTRA_SERVER_ARGS="--tool-call-parser qwen"
export LONG_DECODE_BS="1 2 3 4 6 7 13"
export LONG_DECODE_LADDER="2048,4096"
export QWEN3_VL_MOE_SELECTIVE_DECODE="1"
export QWEN3_VL_MOE_FUSED_DECODE="1"
export QWEN3_VL_MOE_LOWC_DECODE="1"
export QWEN3_VL_MOE_LOWC_FP8="1"
export QWEN3_VL_MOE_LOWC_FP8_PART="all"
export QWEN3_VL_MOE_FUSED_GATE_UP="1"
export QWEN3_VL_MOE_DOWN_NOSWAP="1"
export QWEN3_VL_MOE_BATCHED_EXPERTS="1"
export QWEN3_VL_MOE_DOWN_LOAD_SCALAR="1"
export QWEN3_VL_MOE_EAGER_AFFINITIES="1"
export QWEN3_VL_MOE_ATTN_FUSED_NORM="1"
export QWEN3_VL_MOE_GAMMA_BF16="1"
export QWEN3_VL_MOE_ATTN_QKV_ICOL="1"
export QWEN3_VL_MOE_NORM_DMA_LOAD="1"
export QWEN3_VL_MOE_LOAD_SPREAD="1"
export QWEN3_VL_MOE_LOWC_MIN_TOKENS="1"
export QWEN3_VL_MOE_ATTN_PE_KT="7"
export QWEN3_VL_MOE_ATTN_BSHARD="6"
export QWEN3_VL_LOWC_ROUTE_EARLY="1"
export QWEN3_VL_MOE_ATTN_HWDGE="1"
export QWEN3_VL_MOE_EP_PREFILL="1"
export QWEN3_VL_VISION_SP="1"
export SGLANG_NEURON_MOE_HYBRID_HWDGE="1"
export QWEN3_VL_PREFILL_SP="1"
export QWEN3_VL_MOE_LOWC_T1="1"
export SGLANG_NEURON_DECODE_DIRECT_SUBMIT="1"
export QWEN3_VL_ROPE_ONE_UPLOAD="1"
export QWEN3_VL_MOE_ATTN_ONEXCHG="1"
export QWEN3_VL_MOE_ATTN_BLKPRE="1"
export QWEN3_VL_MOE_T1_OUT_BF16="1"
export QWEN3_VL_MOE_T1_RESID="1"
export QWEN3_VL_LM_HEAD_GREEDY="1"
export QWEN3_VL_MOE_T1_NOX="1"
export QWEN3_VL_MOE_ATTN_HEADSPLIT="1"
export EXTRA_PIP="imagecodecs"
export QWEN3_VL_FAST_PNG="1"
export QWEN3_VL_PIXELS_U8="1"
export QWEN3_VL_PIXELS_U8_DIRECT="1"
export QWEN3_VL_VISION_EARLY="1"
export QWEN3_VL_TOKENIZER_TORCH_THREADS="1"
export QWEN3_VL_IMAGE_PREFETCH="1"
export QWEN3_VL_PROMPT_IDS="1"
export QWEN3_VL_VISION_TIMING="0"
export VISION_IMAGE="cat_512x295.jpg"
export VISION_SERVED_SIZE="512x512"
export QWEN3_VL_VISION_GRID="1,32,32"
export GATE_TAG="_s1hsr"
export TRAFFIC_BENCH="1"
export TRAFFIC_C="1 6 13"
export TRAFFIC_ROUNDS="4"
export TRAFFIC_ARGS="--stagger"
export GATE_TOKENS="128"
export BENCH_C="1"
export GATE_BATCH=""
export BENCH_REQUESTS="4"
export BENCH_TOKENS="400"
export RUN_REFERENCE="0"
export REF_DTYPE="bfloat16"
export SGLANG_NEURON_DEVICE_GRAMMAR="1"
export QWEN3_VL_TOOL_NAME_EARLY="1"
export SGLANG_NEURON_SAMPLER="topk_topp"
export GRAMMAR_BENCH="1"
export GRAMMAR_TAG="gstk"
export GRAMMAR_C="1 6 13"
export AB_CONFIGS="${AB_CONFIGS}"
mkdir -p /cache/a1/e2e
cd /tmp/w/a1q
PLUGIN_SHA=${PLUGIN_SHA:?}
MODEL_DIR=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL_ID'))")
CTX0=$CONTEXT_LENGTH; SAMPLER0=$SGLANG_NEURON_SAMPLER
# AB_CONFIGS: name=VAR=value,VAR=value;... run one after another in this pod, the same node and neighbours
mkdir -p /cache/a1/e2e
IFS=';' read -ra CFGS <<< "$AB_CONFIGS"
for cfg in "${CFGS[@]}"; do
  name=${cfg%%=*}; envs=${cfg#*=}
  [ "$envs" = "$cfg" ] && envs=""
  echo "T $(date +%T) config $name"
  echo "════════ CONFIG $name: $envs ════════"
  unset SGLANG_NEURON_PROFILE_SERVE_RANKS SGLANG_NEURON_PROFILE_SERVE_PHASE SGLANG_NEURON_PROFILE_SERVE_START SGLANG_NEURON_PROFILE_SERVE_STEPS SGLANG_NEURON_DEVICE_GRAMMAR_EARLY_INPUTS SGLANG_NEURON_SAMPLED_DECODE_O2 SGLANG_NEURON_HOST_TRACE SGLANG_NEURON_HOST_TRACE_RANKS SGLANG_NEURON_HOST_TRACE_SPANS SGLANG_NEURON_DECODE_CONTEXT_LADDER
  export CONTEXT_LENGTH=$CTX0 SGLANG_NEURON_SAMPLER=$SAMPLER0 SGLANG_NEURON_DEVICE_GRAMMAR=1 SGLANG_NEURON_DECODE_DIRECT_SUBMIT=1 QWEN3_VL_TOOL_NAME_EARLY=1
  IFS=',' read -ra KVS <<< "$envs"; for kv in "${KVS[@]}"; do [ -n "$kv" ] && export "$kv"; done
  CC=/cache/a1/sg/${PLUGIN_SHA}_hsf${QWEN3_VL_MOE_ATTN_HS_FAST:-0}; export TORCH_NEURONX_NEFF_CACHE_DIR=$CC/neff TORCH_NEURONX_HLO_CACHE_DIR=$CC/hlo NKI_COMPILE_CACHE_URL=$CC/nki; echo "[$name] cache $CC"
  DECODE_ARGS=""
  if [ "$CONTEXT_LENGTH" -gt 4096 ] && [ -n "${LONG_DECODE_BS:-}" ]; then
    DECODE_ARGS="--cuda-graph-bs-decode $LONG_DECODE_BS"; export SGLANG_NEURON_DECODE_CONTEXT_LADDER="$LONG_DECODE_LADDER"
  fi
  echo "[$name] ctx $CONTEXT_LENGTH sampler $SGLANG_NEURON_SAMPLER grammar $SGLANG_NEURON_DEVICE_GRAMMAR direct $SGLANG_NEURON_DECODE_DIRECT_SUBMIT decode args: $DECODE_ARGS ladder ${SGLANG_NEURON_DECODE_CONTEXT_LADDER:-}"
  python3 -m sglang.launch_server --model-path "$MODEL_DIR" --served-model-name "$SERVED_NAME" \
    --host 127.0.0.1 --port 30000 \
    --tp-size "$TP_DEGREE" --ep-size "$EP_DEGREE" --context-length "$CONTEXT_LENGTH" \
    --chunked-prefill-size "$CHUNK" --max-running-requests "$MAX_RUNNING" \
    --max-total-tokens "$MAX_TOTAL_TOKENS" --mem-fraction-static "$MEM_FRACTION" \
    $DECODE_ARGS ${EXTRA_SERVER_ARGS:-} > /cache/a1/e2e/server_$name.log 2>&1 &
  SERVER=$!
  ok=0
  for _ in $(seq 1 720); do
    curl -sf http://127.0.0.1:30000/health >/dev/null 2>&1 && { ok=1; break; }
    kill -0 "$SERVER" 2>/dev/null || break
    sleep 10
  done
  if [ "$ok" != 1 ]; then
    echo "SERVER EXITED ($name) — first traceback / tail:"; grep -n -m1 -A60 "Traceback" /cache/a1/e2e/server_$name.log || true
    tail -30 /cache/a1/e2e/server_$name.log; kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; continue
  fi
  echo "server ready ($name)"
  grep -E "TP0\].*warmup done" /cache/a1/e2e/server_$name.log | head -3 || true
  python3 scripts/sglang_vision_client.py gate --url http://127.0.0.1:30000 --model "$SERVED_NAME" \
    --max-tokens "${GATE_TOKENS:-64}" --runs 3 --dump /tmp/gate_$name.json 2>&1 | sed "s/^/[$name] /" || echo "[$name] GATE CLIENT FAILED"
  cp /tmp/gate_$name.json /cache/a1/e2e/ 2>/dev/null || true
  python3 scripts/sglang_traffic_bench.py --url http://127.0.0.1:30000 --model "$SERVED_NAME" \
    --tokenizer "$MODEL_DIR" --concurrency 1 --rounds "$TRAFFIC_ROUNDS" ${TRAFFIC_ARGS:-} 2>&1 | grep -E "TRAFFIC|chat|moderation" | sed "s/^/[$name] /" || echo "[$name] TRAFFIC FAILED"
  grep -iE "Traceback|error" /cache/a1/e2e/server_$name.log | grep -v Warning | head -5 | sed "s/^/[$name] server: /" || true
  kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true
  [ -n "${SGLANG_NEURON_HOST_TRACE:-}" ] && cp -r "$SGLANG_NEURON_HOST_TRACE" /cache/a1/e2e/trace_$name 2>/dev/null || true
  cp /cache/a1/e2e/server_$name.log /cache/a1/e2e/ 2>/dev/null || true
  if [ -n "${SGLANG_NEURON_PROFILE_SERVE_RANKS:-}" ]; then
    PTAR=/cache/profile/s1pf_${name}_$(date +%Y%m%d%H%M%S).tar
    mkdir -p /cache/profile && tar -cf "$PTAR" -C /tmp/neuron_profile . && echo "PROFILE saved: $PTAR ($(wc -c < "$PTAR") bytes); ntff files: $(tar -tf "$PTAR" | grep -c '\.ntff$')"
    rm -rf /tmp/neuron_profile
  fi
  sleep 20
done

echo "E2E DONE"

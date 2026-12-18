# Qwen3-VL-30B-A3B text on SGLang (trn3, TP16): handoff

What the text optimization thread delivered, how to turn it on, how it was gated, and what is still in flight.
Use it to port this work into the other sglang-neuron branches: Muse Glimmer, and vision plus text.

## Where the code is

- Plugin: github `yahavb/sglang-neuron`, branch `qwen3-vl-moe-text`. It is 55 commits ahead of the fork's `main` and none behind, so it rebases cleanly.
- Job: `qwen3-vl-30b-a3b-sglang-trn3-tp16-traffic-job.yaml` on `main` of this repo. It is the reference: it turns on every shipped flag and prints the plugin commit it ran.
- Image: `public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04`.
- Hardware: trn3, 16 cores, LNC2, TP16.

## Results, against the start of the day

| | start | now |
|---|---|---|
| decode tok/s per request at 1 / 6 / 13 streams | 225 / 100 / 68 | 240 / 112 / 77 |
| decode step at 1 / 6 / 13 streams | 4.44 / 10.0 / 14.7 ms | 4.17 / 8.00 / 11.49 ms |
| chat first token at 1 stream (1,243 tokens in) | ~0.136 s | 0.128–0.130 s |
| moderation first token at 1 stream (544 tokens in) | ~0.097 s | 0.091–0.092 s |
| chat first token at 6 / 13 streams | | 0.360 / 0.658 s |
| GSM8K-500 at 16 parallel | 0.932 | 0.928 (inside run-to-run noise) |

Customer targets: first token 50–100 ms, about 285 tok/s per request, moderation about 115 ms end to end, 13 streams per replica.
Moderation first token meets its target. Chat first token and decode do not yet.

## Files the branch touches

The new model folder is the easy part to port. The shared files can conflict with other branches.

- New: `models/qwen3_vl_moe/` (`sglang_model.py`, `selective.py`, `selective_expert_fused.py`, `fused_gate_up.py`, `kmm.py`), `ops/attention/attn_hwdge.py`, `ops/moe/moe_cte_bf16.py`, `ops/moe/moe_cte_reuse_flag.py`.
- Shared, so merge with care: `env_registry.py`, `general_plugin.py`, `models/catalog.py`, `models/host.py`, `models/qwen3_moe/{moe.py,sglang_model.py}`, `models/transformer/model.py`, `ops/attention/attention_decode_paged.py`, `model_executor/{graph_runner.py,async_execution.py}`, `backend/compile_cache.py`.

Every optimization sits behind an opt-in flag registered in `env_registry.py`. A flag that isn't registered stops the server at startup. With every flag off, behavior is the stock plugin path.

## Shipped optimizations and their flags

All of these are set in the traffic job. Values are as set there.

### Decode, expert compute
- `QWEN3_VL_MOE_SELECTIVE_DECODE=1`: decode runs only the 8 selected experts per token, not all 128.
- `QWEN3_VL_MOE_FUSED_GATE_UP=1`: gate and up are one matmul.
- `QWEN3_VL_MOE_FUSED_DECODE=1`: one fused MoE kernel per layer in decode.
- `QWEN3_VL_MOE_BATCHED_EXPERTS=1`: in the 8-row and 16-row graphs, the expert work is batched across rows.

### Decode, memory traffic
- `QWEN3_VL_MOE_GU_COLTILE=1`: gate/up weights are tiled by column in the 16-row graph.
- `QWEN3_VL_MOE_DOWN_ROWGROUP=1`, `QWEN3_VL_MOE_DOWN_ROWGROUP_T=16`: down weights are loaded in row groups at 16 rows.
- `QWEN3_VL_MOE_DOWN_ROWSTORE=1`: the MoE output is stored by rows, which skips the output transposes.
- `QWEN3_VL_MOE_DOWN_NOSWAP=1`, `QWEN3_VL_MOE_DOWN_LOAD_SCALAR=1`: down weight loads move to the Scalar DMA queue.
- `QWEN3_VL_MOE_DOWN_LOAD_SYNC_EVERY=2`, `QWEN3_VL_MOE_DOWN_LOAD_SYNC_T=8`: in the 8-row graph, every 2nd expert's down load goes on the Sync queue.
- `QWEN3_VL_MOE_NORM_DMA_LOAD=1`, `QWEN3_VL_MOE_GAMMA_BF16=1`: the norm weights load by DMA, in bf16.
- `QWEN3_VL_MOE_LOAD_SPREAD=0`: spreading loads was tested and is **off**.

### Attention
- `QWEN3_VL_MOE_ATTN_FUSED_NORM=1`: the q/k norm is fused into attention.
- `QWEN3_VL_MOE_ATTN_QKV_ICOL=1`: the QKV weight layout changed to cut a transpose.
- `QWEN3_VL_MOE_ATTN_HWDGE=1`: attention loads use the hardware DMA path.

### Prefill (first token)
- `SGLANG_NEURON_PREFILL_MOE_BLOCKS=512:512:140,1024:600:136,1024:1024:160,2048:1400:172,2048:2048:224`: a prefill ladder of `bucket:max_real_tokens:expert_blocks`. A prompt runs on the smallest rung that fits, and if its experts need more blocks it reruns on the full graph. The 1.2k-token chat prompt runs on the 1,400 rung. A rung's row count is looked up by its block count, so two rungs in one bucket need different block counts.
- `QWEN3_VL_MOE_CTE_HWDGE=1`, `QWEN3_VL_MOE_CTE_HWDGE_SPLIT=3`: prefill expert weight loads use the hardware DMA path, with every 3rd load issued from the Scalar queue.
- `QWEN3_VL_PREFILL_AR_REAL=1`: prefill all-reduces only the real-token rows, rounded up to 128, not the padded bucket.
- `QWEN3_VL_MOE_AFF_ONEHOT=1`: prefill routing weights come from a one-hot compare instead of a scatter, which removes a chain of indirect copies.
- `QWEN3_VL_MOE_EAGER_AFFINITIES=1`: routing weights are computed eagerly.

### Serving
- `SGLANG_NEURON_DECODE_CONTEXTS=2048,4096,8192,16384`: the decode context buckets. Decode graphs at 1, 8 and 16 rows serve 1, 6 and 13 streams.

## How changes were gated

- Decide only on **unprofiled serving** numbers, comparing each change with shipped on the **same node**. The standalone layer test overstates gains. Node-to-node noise is about 2–3 ms of first token.
- Pin timing runs to an empty node by name. One trn3 node can hold two TP16 jobs, and a neighbor skews timing.
- Accuracy:
  - GSM8K-500 at 8 in parallel gives identical answers run to run, so any change in answers is a real change. This is the strict gate.
  - At 16 in parallel, two runs of the same code differ by about 12 answers.
  - Batch size alone changes some bf16 answers.
- GSM8K prompts are at most 934 tokens, so they never reach the 1,280 or 1,400 rungs. For prefill ladder changes, run GSM8K-500 with `--num-shots` set so prompts land in the rung under test. Each worked example is about 176 tokens: 6 gives about 1.1–1.25k tokens, 8 gives 1.5–1.6k. Turn the prefix cache off (`--disable-radix-cache`), or the shared examples are served from cache and only each 80–100-token question is prefilled. Compare answers with and without the change.

## Tried and dropped (don't redo)

- Decode:
  - per-core expert dedupe;
  - V-unbatched attention;
  - K-gather overlap;
  - chunked all-reduce;
  - splitting copies between Vector and Scalar;
  - GpSimd weight loads;
  - norm on GpSimd (slower) or Vector (doesn't compile);
  - reading gate/up in place;
  - exp/log norm;
  - half-batch overlap;
  - 1-row down split;
  - column tiles plus the load split in the 8-row graph.
- Prefill:
  - 64-token blocks (shape error);
  - splitting every 2nd, 4th or 5th load (weaker than every 3rd);
  - Vector or Tensor queue DMA (not allowed);
  - a 768 rung (wrong output);
  - building the token-to-expert map in torch (first token 1.9 s);
  - a separate buffer per expert in that map;
  - running o_proj straight from the per-head attention output;
  - writing all-reduced rows back in place;
  - a 1,280 rung (`2048:1280:171`, reverted from main): chat first token 0.128–0.130 -> 0.126–0.127 s with no reruns, but the 6-example, prefix-cache-off GSM8K-500 gate changed 10 of 500 answers (0.932 with it, 0.924 without);
  - splitting each prefill all-reduce into 2 or 4 parts (plugin branch `q3vl-arsplit`, `QWEN3_VL_PREFILL_AR_SPLIT`). Two parts gained 1–2 ms over the 1,408-row setup, but nothing on top of the 1,280 rung: 0.127 / 0.093 s against 0.126–0.127 / 0.091–0.092 s on node 59. Four parts was slower, 0.132 / 0.096 s.
- fp8 experts (branch `q3vl-fp8`, plugin 7d48298): 7.14 / 10.72 ms at 6 / 13 streams, but no gain at 1 stream. Off by user decision.

## Where the time goes now

- **Decode, 1 stream, 4.17 ms per step:** two TP16 all-reduces per layer cost about 1.4 ms of idle per step. A 32 KB all-reduce has a floor of 13.1 µs and runs at 13.9–15 µs in the graph. This is fixed latency, and the mesh algorithm is the only one offered. Reaching 285 tok/s needs 3.5 ms per step.
- **Prefill, chat 1,243 tokens:** 117.6 ms of kernel time, of which 32.3 ms is idle. About 9.2 ms is the two collectives per layer, 5.8 MB each at about 58 GB/s. About 2.4 ms is the token-to-expert map's per-expert chain.

## Speculative decoding (n-gram, measured, not shipped)

- Code: plugin branch `qwen3-vl-spec` at d42f506. It reuses SGLang core's own NGRAM worker. The plugin adds only the verify graphs for k+1 tokens per row (nkilib attention with up to 8 query tokens per row and the real tree mask), the verify metadata, and the KV move for accepted tokens.
- Flags: `SGLANG_NEURON_SPEC_VERIFY_TOKENS=4` with `--speculative-algorithm NGRAM --speculative-num-draft-tokens 4 --speculative-ngram-max-bfs-breadth 1 --disable-overlap-schedule`, decode buckets `1 4 8 16`. Breadth 1 is forced because SGLang refuses a wider tree with page size 128.
- Varied chat prompts, decode tok/s per request at 1 / 6 / 13 streams: 131.5 / 70.2 / 49.8. Shipped is about 240 at 1 stream and 77 at 13. First token: 0.129 / 0.148 / 0.177 s.
- Repeated-report prompts: 275.8 / 120.8 / 63.5. This is the only case that beats shipped.
- Acceptance length: about 1.75 at 1 stream, 2.5 at 6, 2.9 at 13. GSM8K-500 at 8 parallel: 0.928. The same-day baseline answer check was pending.
- Verify step, best measured windows: 7.8 ms for 4 tokens, about 23 ms for 32 tokens, about 42 ms for 64 tokens. Plain decode is 4.17 / about 8 / 11.48 ms for 1 / 8 / 16 rows. More tokens touch more distinct experts, so the MoE cost grows with tokens, and turning off the overlap scheduler adds a few ms. 285 tok/s at 13 streams is out of reach for speculative decoding on this kernel.
- SGLang hooks that are missing, so the plugin replaces them: `reconstruct_tree` imports sgl_kernel when the module loads. `verify_tree_greedy_func`, `fill_front_out_cache_loc_func`, `fill_accept_out_cache_loc_func` and `reconstruct_indices_from_tree_mask_func` have no out-of-tree hook; only `get_speculative_cache_locs_fn` does. `eagle_sample` reads logits only, so a graph that returns token ids has to fake them. The KV pool needs `enable_kv_cache_copy` and `move_kv_cache`.
- Published EAGLE3 heads: AngelSlim/Qwen3-VL-30B-A3B-Instruct_eagle3 and nm-testing/Speculator-Qwen3-30B-MOE-VL-Eagle3. Both are untried; a draft step adds about 1.5–2 ms per token.

## In flight when this was written

- Speculative decoding: first numbers are in (section below). The shipped-baseline rerun for the same-day comparison and the GSM8K answer check was still running.

The branch head and the traffic job together are the port target.

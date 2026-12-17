# Qwen3-VL-30B-A3B video on trn3, TP2 (torch.compile neuron)

Settings: the Muse-Glimmer-30B video, prompt, frames; greedy, 256 new tokens; m-lnc2 (2 cores).
Answer gate: the 256 tokens match the earlier compiled runs ("A close-up shot captures a white cat with a fluffy
coat, wearing a pair of brown sunglasses..."). Against eager the answer differs from token 1, a near-tie
(margin under 0.2), so the gate is compiled-vs-compiled, all 256 tokens and margins.

Default rung of qwen3-vl-30b-a3b-video-job.yaml: V5XAGD, the best passing configuration.

## Changes that landed (full 48-layer model)

1. Batched experts kernel and the down projection without the swap: the base of every row below.
2. Fused decode attention (nkilib attention_block_tkg) with HWDGE loads, QKV column split, batch shard: 117.5 tok/s.
3. QKV head-group split across the two cores (each core computes its Q group and its K/V head, plus all V heads
   and on the last core all K heads, because the kernel copies V from every core to one shared buffer):
   attention 48.6 -> 40.5 us per layer in the bench. Full model 125.58 tok/s, vision 0.082 s, TTFT 0.641 s, answer matches.
4. Experts output stored directly as one bf16 row (no transpose round trip): experts 62.9 -> 60.0 us in the bench.
   Full model 127.64 tok/s, vision 0.081 s, TTFT 0.949 s; all 256 tokens and margins identical to row 3. Best passing.

## Where the step goes (24-layer ablations, 222.5 tok/s base, noise 0.4%)

Per layer 144.5 us: experts kernel about 58 us, attention about 43 us, router about 12 us, the rest norms and
collectives. Fixed per step about 1.03 ms, of which the output projection plus top-2 is 0.83 ms.

## Tried and refuted

1. Activation-table trim in the attention kernel: at most 0.3 us; one variant slower (49.5 us).
2. Experts gate/up activations on 128 lanes: 60.0 -> 54.9 us in the bench, no gain in the full model.
3. NKI router kernel: no gain (220.9 vs 222.5 tok/s at 24 layers).
4. Fast router (top-k of logits, softmax over k, same math): slower at 24 layers (235.9 vs 238.2).
5. Per-rank top-2 of the output projection, gathered: 128.29 tok/s but the answer differs from token 2.
6. NKI output-projection kernel (vocab split over the 2 cores, local top-2, sum all-reduce of rank slots):
   134.27 tok/s, TTFT 0.907 s, but the answer drifts about 60 tokens in ("a serene beach scene" vs "a body of
   water"). In the bench its logits are bit-identical to the stock compiled projection. Inside one compiled graph next to the
   stock projection (24 layers), it gives a different top-1 or margin on almost every step, so the in-graph output
   is not ordered with its readers (a sync hazard), not a math error. A core barrier on the shared output
   (QV_LM_BARRIER=1, rung V5XAGB) did not help: 134.28 tok/s, TTFT 0.639 s, vision 0.081 s, the same drifted answer
   and margins, so the in-graph difference is not the cross-core write race. Unexplained. Not landed.

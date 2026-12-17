# Optimization loops for Qwen3-VL-30B-A3B

Paste one of these into Claude Code. Only one `/loop` runs at a time: a new one replaces the old.

## Text only (vLLM and SGLang)

```
/loop Qwen3-VL-30B-A3B text on vLLM and SGLang, trn2 then trn3: keep a run going at all times. For each stack, measure decode tok/s and TTFT, compute the theoretical ceiling, explain the gap from measured operations, make a plan, implement the next fix, re-measure with GSM8K as the accuracy gate. Never stop to ask; report each result in a few lines.
```

## Text and video, in parallel on trn3

```
/loop Qwen3-VL-30B-A3B on trn3-dev1, two tracks in parallel, keep a run going on each at all times.
Track 1, text (vLLM and SGLang): measure decode tok/s and time to first token, compute the theoretical ceiling, explain the gap from measured operations, plan, implement the next fix, re-measure with GSM8K as the accuracy gate.
Track 2, video: run the same video, prompt, frames and greedy 256 tokens as ~/Muse-Glimmer-30B's video job, on its own branch of the qwen3-vl repo with its own job yaml, like the other branches. Gate on the answer matching the eager run. Measure the vision encoder time, first token time and decode tok/s, compute the ceiling for each, explain the gap from a profile, plan, implement the next fix, re-measure.
Never stop to ask; report each result in a few lines.
```

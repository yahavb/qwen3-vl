# SPDX-License-Identifier: Apache-2.0
"""Register the text-only Neuron Qwen3VLMoeForConditionalGeneration with vLLM (every process, via the entry point).

It replaces vLLM's own (GPU, multimodal) class for this architecture. The class is not multimodal, so vLLM serves the
checkpoint as a text model: it builds no processor and accepts no image or video input."""

ARCH = "Qwen3VLMoeForConditionalGeneration"
IMPL = "qwen3_vl_moe_text_neuron.factory:Qwen3VLMoeForConditionalGeneration"


def register() -> None:
    from vllm import ModelRegistry

    ModelRegistry.register_model(ARCH, IMPL)

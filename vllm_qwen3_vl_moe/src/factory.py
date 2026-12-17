# SPDX-License-Identifier: Apache-2.0
"""Qwen3VLMoeForConditionalGeneration, text only, on vllm-neuron's Qwen3-MoE contrib model (qwen3_moe_neuron).

The language model of Qwen3-VL-30B-A3B is Qwen3-30B-A3B's (48 layers, GQA 32/4 with the QK norm, 128 SiLU experts,
softmax top-8, renormalized). Three things differ, all handled here:
- the config: the language model's fields are under ``text_config``; ``tie_word_embeddings`` stays at the top;
- the checkpoint keys: under ``model.language_model.`` (``lm_head.weight`` stays at the top);
- the experts: stored fused per layer, ``mlp.experts.gate_up_proj`` [E, H, 2I] (gate columns first) and
  ``mlp.experts.down_proj`` [E, I, H], against Qwen3-MoE's per-expert ``[I, H]`` / ``[H, I]`` linears.
The RoPE is an interleaved M-RoPE; for text the three position ids are equal, so it is plain RoPE at rope_theta. The
model has no SupportsMRoPE, so the runner gives it 1-D positions."""

import copy
import os

import torch
from transformers import PretrainedConfig

from qwen3_moe_neuron.factory import Qwen3MoeForCausalLM as _Qwen3MoeFactory
from qwen3_moe_neuron.factory import _current_vllm_config
from qwen3_moe_neuron.model import Qwen3MoeForCausalLM as _Qwen3MoeModel
from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader, set_weight_loader

SRC = "model.language_model."


def text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
    """The language model's config, with the top-level tie_word_embeddings and dtype."""
    text = getattr(hf_config, "text_config", None)
    if text is None:
        return hf_config
    text = copy.deepcopy(text)
    text.tie_word_embeddings = bool(getattr(hf_config, "tie_word_embeddings", False))
    for name in ("dtype", "torch_dtype"):
        if getattr(text, name, None) is None and getattr(hf_config, name, None) is not None:
            setattr(text, name, getattr(hf_config, name))
    return text


def _checkpoint_key(key: str) -> str:
    return SRC + key[len("model."):] if key.startswith("model.") else key


def _fused_expert_loaders(moe) -> None:
    """Point a Qwen3MoeSparseMoeBlock's expert weights at the fused checkpoint tensors: this rank's experts
    [lo, lo + E_local) and its share of the intermediate dim (shard = rank % expert TP degree, as the stock loaders)."""
    lo, local, tp = moe.ep_rank * moe.num_local_experts, moe.num_local_experts, moe.tp_degree
    rows, intermediate = moe.intermediate_size_per_rank, moe.intermediate_size_per_rank * moe.tp_degree
    experts = slice(lo, lo + local)

    def gate_up(slices: list, rank: int) -> torch.Tensor:
        # [E, H, 2I] -> [E_local, H, 2 * I / tp], gate columns first
        s = (rank % tp) * rows
        return torch.cat([slices[0][experts, :, s:s + rows],
                          slices[0][experts, :, intermediate + s:intermediate + s + rows]], dim=-1)

    def down(slices: list, rank: int) -> torch.Tensor:
        # [E, I, H] -> [E_local, I / tp, H]
        s = (rank % tp) * rows
        return slices[0][experts, s:s + rows, :]

    set_weight_loader(moe.gate_up_proj_weight, SafetensorsWeightLoader(transform=gate_up))
    set_weight_loader(moe.down_proj_weight, SafetensorsWeightLoader(transform=down))


# opt-in: decode experts in moe_block_tkg's selective mode, each token reading only its top-k experts (not all E).
# Selective mode indexes experts globally, so every expert must be local: no --enable-expert-parallel, and the kernel
# needs the per-rank expert intermediate (768 / TP) to be a multiple of 128, i.e. TP 1 or 2 for this model.
SELECTIVE_ENV = "QWEN3_VL_MOE_SELECTIVE_DECODE"


def _selective_forward_decode(moe):
    import nki.language as nl
    import vllm_neuron.functional as NF
    from nkilib.core.utils.common_types import ActFnType, ExpertAffinityScaleMode, RouterActFnType

    def forward_decode(hidden_states, gamma):
        output = NF.moe_block_tkg(
            inp=hidden_states.unsqueeze(0), gamma=gamma.unsqueeze(0).to(torch.float32),
            router_weights=moe.router_weight.T, expert_gate_up_weights=moe._gate_up_4d(),
            expert_down_weights=moe.down_proj_weight, top_k=moe.num_experts_per_token, eps=moe.rms_norm_eps,
            router_act_fn=RouterActFnType.SOFTMAX, router_pre_norm=True, norm_topk_prob=moe.norm_topk_prob,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE, hidden_act_fn=ActFnType.SiLU,
            router_mm_dtype=nl.bfloat16, is_all_expert=False, skip_router_logits=True,
        )
        output = output.reshape(hidden_states.shape)
        if moe.moe_group.world_size > 1:
            output = moe.moe_group.all_reduce(output)
        return output

    return forward_decode


class Qwen3VLMoeTextModel(_Qwen3MoeModel):
    """The Qwen3-MoE BF16 model, read from a Qwen3-VL-MoE checkpoint."""

    def __init__(self, config):
        super().__init__(config)
        selective = os.environ.get(SELECTIVE_ENV, "0") == "1"
        for layer in self.model.layers:
            _fused_expert_loaders(layer.mlp)
            if selective:
                moe = layer.mlp
                if moe.ep_degree != 1 or moe.intermediate_size_per_rank % 128:
                    raise ValueError(f"{SELECTIVE_ENV}=1 needs every expert local (no --enable-expert-parallel) and a "
                                     f"per-rank expert intermediate that is a multiple of 128 (got EP {moe.ep_degree}, "
                                     f"{moe.intermediate_size_per_rank}): use TP 1 or 2")
                moe.forward_decode = _selective_forward_decode(moe)

    def checkpoint_mappings(self) -> dict:
        out = {}
        for dst, src in super().checkpoint_mappings().items():
            if dst.endswith(".mlp.gate_up_proj_weight"):
                src = [dst.removesuffix(".mlp.gate_up_proj_weight") + ".mlp.experts.gate_up_proj"]
            elif dst.endswith(".mlp.down_proj_weight"):
                src = dst.removesuffix(".mlp.down_proj_weight") + ".mlp.experts.down_proj"
            out[dst] = [_checkpoint_key(k) for k in src] if isinstance(src, list) else _checkpoint_key(src)
        return out


class Qwen3VLMoeForConditionalGeneration(_Qwen3MoeFactory):
    """vLLM's registry class for the architecture; from_configs builds Qwen3VLMoeTextModel over text_config."""

    @classmethod
    def _select_implementation(cls, hf_config, neuron_config):
        text = text_config(hf_config)
        vllm_config = _current_vllm_config()
        tp_size = 1
        if vllm_config is not None:
            tp_size = int(vllm_config.parallel_config.tensor_parallel_size)
        cls._validate_config(text, neuron_config, tp_size)
        if vllm_config is not None and vllm_config.model_config is not None:
            cls._validate_prefill_chunking(
                (vllm_config.additional_config or {}).get("neuron_config") or {},
                max_num_batched_tokens=vllm_config.scheduler_config.max_num_batched_tokens,
                max_model_len=vllm_config.model_config.max_model_len,
                cache_dtype=vllm_config.cache_config.cache_dtype,
            )
        return Qwen3VLMoeTextModel.from_configs(text, neuron_config)

    @classmethod
    def from_configs(cls, hf_config=None, neuron_config=None, *, text_neuron_config=None,
                     encoder_neuron_config=None):
        """Both runner call forms: (hf_config, neuron_config), and the multimodal one the runner uses when the
        checkpoint has a vision config (hf_config=, text_neuron_config=, encoder_neuron_config=). The encoder config
        is unused: this model has no vision tower."""
        return cls._select_implementation(hf_config, neuron_config if neuron_config is not None else text_neuron_config)

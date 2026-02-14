"""
Qwen2 target model with multi-mode attention for speculative decoding inference.

This module provides a modified Qwen2ForCausalLM that supports multiple attention
execution modes needed by the speculative decoding pipeline, mirroring the
LlamaForCausalLM interface but using Qwen2-specific components (config, RoPE, etc.).

Supports the same execution modes as the Llama variant:
- prefill, decoding, tree_decoding, glide_training

Reference: LongSpec (https://arxiv.org/abs/2502.17421)
"""

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import is_flash_attn_2_available, logging
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from flash_attn import flash_attn_func, flash_attn_with_kvcache

if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

logger = logging.get_logger(__name__)


class Qwen2RMSNorm(nn.Module):
    """RMSNorm for Qwen2."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Qwen2RotaryEmbedding(nn.Module):
    """Rotary position embeddings for Qwen2."""

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.config = config
        head_dim = config.hidden_size // config.num_attention_heads
        self.inv_freq = 1.0 / (
            config.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(x.device)
        freqs = torch.einsum("bi,j->bij", position_ids.float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q and k tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class Qwen2MLP(nn.Module):
    """Qwen2 MLP with SiLU gate."""

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Qwen2Attention(nn.Module):
    """Multi-headed attention with multiple execution modes for Qwen2."""

    def __init__(self, config: Qwen2Config, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = Qwen2RotaryEmbedding(config)
        self.K_Cache = None
        self.V_Cache = None
        self.max_len = 512
        self.last_layer = (config.num_hidden_layers == self.layer_idx + 1) if layer_idx is not None else False
        self.softmax_scale = 1 / (self.head_dim ** 0.5)
        self.range_indices = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cache_lens: Optional[torch.Tensor] = None,
        tree_mask: Optional[torch.Tensor] = None,
        exec_type: str = "training",
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        kv_cache = None
        if exec_type == "prefill":
            y = self.prefill(hidden_states, position_embeddings)
        elif exec_type == "decoding":
            y = self.decoding(hidden_states, position_embeddings, cache_lens)
        elif exec_type == "glide_training":
            y, kv_cache = self.glide_training(hidden_states, position_embeddings)
        elif exec_type == "tree_decoding":
            y = self.tree_decoding(hidden_states, position_embeddings, cache_lens, tree_mask)
        else:
            raise ValueError(f"Unknown exec_type: {exec_type}")
        return y, kv_cache

    def prefill(self, hidden_states, position_embeddings):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        self.K_Cache = query_states.new_zeros((bsz, q_len + self.max_len + 128, self.num_key_value_heads, self.head_dim))
        self.V_Cache = query_states.new_zeros((bsz, q_len + self.max_len + 128, self.num_key_value_heads, self.head_dim))
        self.K_Cache[:, :q_len] = key_states
        self.V_Cache[:, :q_len] = value_states
        self.range_indices = torch.arange(1024, device=self.K_Cache.device)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))
        return attn_output

    def decoding(self, hidden_states, position_embeddings, cache_lens):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_with_kvcache(
            query_states, self.K_Cache, self.V_Cache,
            key_states, value_states,
            causal=True, cache_seqlens=cache_lens.int(),
        )
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))
        return attn_output

    def tree_decoding(self, hidden_states, position_embeddings, cache_lens, tree_mask):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        bsz_idx = torch.arange(bsz, device=hidden_states.device).unsqueeze(-1)
        seq_idx = cache_lens.unsqueeze(-1) + torch.arange(q_len, device=hidden_states.device).unsqueeze(0)
        self.K_Cache[bsz_idx, seq_idx] = key_states
        self.V_Cache[bsz_idx, seq_idx] = value_states

        max_kv_len = (cache_lens + q_len).max().item()
        K_total = self.K_Cache[:, :max_kv_len].transpose(1, 2)
        V_total = self.V_Cache[:, :max_kv_len].transpose(1, 2)
        K_total = K_total.repeat_interleave(self.num_key_value_groups, dim=1)
        V_total = V_total.repeat_interleave(self.num_key_value_groups, dim=1)

        query_t = query_states.transpose(1, 2)
        scores = torch.matmul(query_t, K_total.transpose(2, 3)) * self.softmax_scale
        full_mask = tree_mask.unsqueeze(1).bool()
        scores = scores.masked_fill(~full_mask, float("-inf"))
        attn_weights = F.softmax(scores.float(), dim=-1)
        attn_output = torch.matmul(attn_weights.to(V_total.dtype), V_total)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output

    def glide_training(self, hidden_states, position_embeddings):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))
        kv_cache = (key_states, value_states) if self.last_layer else None
        return attn_output, kv_cache


class Qwen2DecoderLayer(nn.Module):
    """Qwen2 decoder layer with multi-mode attention."""

    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Qwen2Attention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, cache_lens=None, tree_mask=None, exec_type="prefill"):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, kv_cache = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            cache_lens=cache_lens,
            tree_mask=tree_mask,
            exec_type=exec_type,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, kv_cache


class Qwen2Model(nn.Module):
    """Qwen2 model (transformer body) with multi-mode execution."""

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config)

    def forward(self, input_ids, position_ids=None, cache_lens=None, tree_mask=None, exec_type="prefill", inputs_embeds=None):
        if inputs_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        if position_ids is None:
            position_ids = torch.arange(0, hidden_states.size(1), device=hidden_states.device).unsqueeze(0)
            if cache_lens is not None:
                position_ids = position_ids + cache_lens.unsqueeze(-1)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        all_kv_caches = []
        for layer in self.layers:
            hidden_states, kv_cache = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                cache_lens=cache_lens,
                tree_mask=tree_mask,
                exec_type=exec_type,
            )
            if kv_cache is not None:
                all_kv_caches.append(kv_cache)

        hidden_states = self.norm(hidden_states)
        past_key_values = all_kv_caches[-1] if all_kv_caches else None
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Qwen2ForCausalLM(PreTrainedModel):
    """Qwen2 for causal language modeling with multi-mode attention."""
    config_class = Qwen2Config
    base_model_prefix = "model"

    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def set_max_gen_len(self, max_gen_len: int) -> None:
        for layer in self.model.layers:
            layer.self_attn.max_len = max_gen_len

    def forward(self, input_ids, position_ids=None, cache_lens=None, exec_type="prefill", tree_mask=None, **kwargs):
        return self.model(
            input_ids,
            position_ids=position_ids,
            cache_lens=cache_lens,
            exec_type=exec_type,
            tree_mask=tree_mask,
        )

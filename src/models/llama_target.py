"""
Llama target model with multi-mode attention for speculative decoding inference.

This module provides a modified LlamaForCausalLM that supports multiple attention
execution modes needed by the speculative decoding pipeline:
- prefill: Process the full prompt with Flash Attention and initialize KV cache
- decoding: Standard autoregressive token-by-token generation with KV cache
- tree_decoding: Tree-structured parallel verification of speculative candidates
- glide_training: Forward pass that returns KV cache for the GLIDE draft layer

The model uses Flash Attention 2 for efficient prefill and KV cache operations,
and supports Grouped Query Attention (GQA).

Reference: LongSpec (https://arxiv.org/abs/2502.17421)
"""

import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    is_torchdynamo_compiling,
    logging,
)
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    LlamaMLP,
    rotate_half,
    apply_rotary_pos_emb,
    repeat_kv,
)

from flash_attn import flash_attn_func, flash_attn_with_kvcache

if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

logger = logging.get_logger(__name__)


class LlamaAttention(nn.Module):
    """
    Multi-headed attention supporting multiple execution modes for speculative decoding.

    Manages its own KV cache for prefill/decode cycles and supports tree-structured
    attention masks for parallel verification of draft token trees.
    """

    def __init__(self, config: LlamaConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)
        self.K_Cache = None
        self.V_Cache = None
        self.answer_K_Cache = None
        self.answer_V_Cache = None
        self.max_len = 512
        self.log_ratio = math.log(0.7)
        self.prefix_lens = None
        self.last_layer = (config.num_hidden_layers == self.layer_idx + 1) if layer_idx is not None else False
        self.softmax_scale = 1 / (128 ** 0.5)
        self.range_indices = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cache_lens: Optional[torch.Tensor] = None,
        flex_attn=None,
        tree_mask: Optional[torch.Tensor] = None,
        exec_type: str = "training",
        induction_head: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        kv_cache = None
        if exec_type == "prefill":
            y = self.prefill(hidden_states, position_embeddings)
        elif exec_type == "decoding":
            y = self.decoding(hidden_states, position_embeddings, cache_lens)
        elif exec_type == "training":
            y = self.training_fwd(hidden_states, position_embeddings)
        elif exec_type == "glide_training":
            y, kv_cache = self.glide_training(hidden_states, position_embeddings, induction_head)
        elif exec_type == "tree_decoding":
            y = self.tree_decoding(hidden_states, position_embeddings, cache_lens, tree_mask)
        elif exec_type == "prefill_torch":
            y = self.prefill_torch(hidden_states, position_embeddings)
        elif exec_type == "decoding_torch":
            y = self.decoding_torch(hidden_states, position_embeddings, cache_lens)
        else:
            raise ValueError(f"Unknown exec_type: {exec_type}")
        return y, kv_cache

    def prefill(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Process prompt with Flash Attention and initialize KV cache."""
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        # Initialize KV cache
        self.K_Cache = query_states.new_zeros((bsz, q_len + self.max_len + 128, self.num_key_value_heads, self.head_dim))
        self.V_Cache = query_states.new_zeros((bsz, q_len + self.max_len + 128, self.num_key_value_heads, self.head_dim))
        self.K_Cache[:, :q_len] = key_states
        self.V_Cache[:, :q_len] = value_states
        self.range_indices = torch.arange(1024, device=self.K_Cache.device)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))

        return attn_output

    def decoding(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cache_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Single-step autoregressive decoding with KV cache update."""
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

    def tree_decoding(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cache_lens: torch.Tensor,
        tree_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Tree-structured parallel verification decoding."""
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        # Write to KV cache
        bsz_idx = torch.arange(bsz, device=hidden_states.device).unsqueeze(-1)
        seq_idx = cache_lens.unsqueeze(-1) + torch.arange(q_len, device=hidden_states.device).unsqueeze(0)
        self.K_Cache[bsz_idx, seq_idx] = key_states
        self.V_Cache[bsz_idx, seq_idx] = value_states

        # Full KV including new tokens
        max_kv_len = (cache_lens + q_len).max().item()
        K_total = self.K_Cache[:, :max_kv_len].transpose(1, 2)
        V_total = self.V_Cache[:, :max_kv_len].transpose(1, 2)
        K_total = K_total.repeat_interleave(self.num_key_value_groups, dim=1)
        V_total = V_total.repeat_interleave(self.num_key_value_groups, dim=1)

        query_t = query_states.transpose(1, 2)
        scores = torch.matmul(query_t, K_total.transpose(2, 3)) * self.softmax_scale
        # Apply tree mask (already includes causal structure)
        full_mask = tree_mask.unsqueeze(1).bool()
        scores = scores.masked_fill(~full_mask, float("-inf"))
        attn_weights = F.softmax(scores.float(), dim=-1)
        attn_output = torch.matmul(attn_weights.to(V_total.dtype), V_total)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)

        attn_output = self.o_proj(attn_output)
        return attn_output

    def glide_training(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        induction_head: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass returning KV cache for the GLIDE draft layer."""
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

    def training_fwd(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Standard causal attention for training."""
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))
        return attn_output

    def prefill_torch(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Prefill using standard PyTorch attention (Flash Attention fallback)."""
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        self.K_Cache = query_states.new_zeros((bsz, self.num_key_value_heads, q_len + self.max_len, self.head_dim))
        self.V_Cache = query_states.new_zeros((bsz, self.num_key_value_heads, q_len + self.max_len, self.head_dim))
        self.K_Cache[:, :, :q_len, :] = key_states.transpose(1, 2)
        self.V_Cache[:, :, :q_len, :] = value_states.transpose(1, 2)
        self.range_indices = torch.arange(1024, device=self.K_Cache.device)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))
        return attn_output

    def decoding_torch(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cache_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Standard PyTorch decoding (Flash Attention fallback)."""
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=1)

        self.K_Cache[:, :, cache_lens: cache_lens + q_len, :] = key_states
        self.V_Cache[:, :, cache_lens: cache_lens + q_len, :] = value_states
        K_total = torch.cat((self.K_Cache[:, :, :cache_lens, :], key_states), dim=2)
        V_total = torch.cat((self.V_Cache[:, :, :cache_lens, :], value_states), dim=2)
        K_total = K_total.repeat_interleave(self.num_key_value_groups, dim=1).transpose(3, 2)
        V_total = V_total.repeat_interleave(self.num_key_value_groups, dim=1)
        mask = torch.triu(torch.ones(q_len, q_len, device=query_states.device), diagonal=1).bool()
        total_mask = torch.cat((torch.zeros((q_len, cache_lens), device=query_states.device, dtype=bool), mask), dim=1)
        scores = torch.matmul(query_states, K_total) * self.softmax_scale
        scores = scores.masked_fill(total_mask, float("-inf"))
        attn_weights = F.softmax(scores.float(), dim=-1)
        attn_output = torch.matmul(attn_weights.to(V_total.dtype), V_total)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output


class LlamaDecoderLayer(nn.Module):
    """Llama decoder layer with multi-mode attention support."""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = LlamaAttention(config=config, layer_idx=layer_idx)
        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        cache_lens: Optional[torch.Tensor] = None,
        flex_attn=None,
        tree_mask: Optional[torch.Tensor] = None,
        exec_type: str = "prefill",
        induction_head: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        hidden_states, kv_cache = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            cache_lens=cache_lens,
            flex_attn=flex_attn,
            tree_mask=tree_mask,
            exec_type=exec_type,
            induction_head=induction_head,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, kv_cache


class LlamaModel(nn.Module):
    """Llama model (transformer body) with multi-mode execution."""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cache_lens: Optional[torch.Tensor] = None,
        flex_attn=None,
        tree_mask: Optional[torch.Tensor] = None,
        exec_type: str = "prefill",
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> BaseModelOutputWithPast:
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
                flex_attn=flex_attn,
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


class LlamaForCausalLM(PreTrainedModel):
    """Llama for causal language modeling with multi-mode attention."""
    config_class = LlamaConfig
    base_model_prefix = "model"

    def __init__(self, config: LlamaConfig):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def set_max_gen_len(self, max_gen_len: int) -> None:
        """Set the maximum generation length for all attention layers' KV caches."""
        for layer in self.model.layers:
            layer.self_attn.max_len = max_gen_len

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        cache_lens: Optional[torch.Tensor] = None,
        exec_type: str = "prefill",
        tree_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        return self.model(
            input_ids,
            position_ids=position_ids,
            cache_lens=cache_lens,
            exec_type=exec_type,
            tree_mask=tree_mask,
        )

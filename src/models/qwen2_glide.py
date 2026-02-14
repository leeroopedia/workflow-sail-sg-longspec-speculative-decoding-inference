"""
Qwen2 GLIDE inference model for speculative decoding.

This module implements the Qwen2Glide model, the Qwen2 counterpart of LlamaGlide.
It pairs a frozen Qwen2 target LLM with a single-layer GLIDE draft model for
accelerated inference via speculative decoding.

Supports the same generation methods as LlamaGlide:
- vanilla_generate, spec_generate, tree_spec_generate

Reference: LongSpec (https://arxiv.org/abs/2502.17421)
"""

import random
import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from dataclasses import dataclass

from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.utils import ModelOutput
from transformers.modeling_utils import PreTrainedModel
from flash_attn import flash_attn_func, flash_attn_with_kvcache

from src.models.qwen2_target import (
    Qwen2ForCausalLM,
    Qwen2RMSNorm,
    Qwen2RotaryEmbedding,
    Qwen2MLP,
    apply_rotary_pos_emb,
)
from src.kernels.triton_tree_attn import attention as tree_attention


@dataclass
class CausalLMOutputWithPast(ModelOutput):
    llm_loss: Optional[torch.FloatTensor] = None
    loss: Optional[torch.FloatTensor] = None


class GlideAttention(nn.Module):
    """
    GLIDE attention module for Qwen2 supporting self-attention and cross-attention modes.

    Mirrors the Llama GlideAttention but uses Qwen2-specific components.
    """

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
        self.attention_dropout = config.attention_dropout

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = Qwen2RotaryEmbedding(config=self.config)
        self.K_Cache = None
        self.V_Cache = None
        self.max_len = 512
        self.prefix_lens = None
        self.softmax_scale = 1 / (self.head_dim ** 0.5)
        self.range_indices = torch.arange(1024)

        self.set_torch_mask()

    def set_torch_mask(self, max_len: int = 4096, block_size: int = 4) -> None:
        q_idx = torch.arange(max_len).view(-1, 1)
        kv_idx = torch.arange(max_len).view(1, -1)
        self.torch_mask = q_idx // block_size > kv_idx // block_size
        self.torch_mask = self.torch_mask.cuda() if torch.cuda.is_available() else self.torch_mask
        self.torch_mask[:4, :4] = True

    def forward(self, hidden_states, position_embeddings, cache_lens=None, exec_type="training", k_cache=None, v_cache=None, llm_kv_len=None, tree_mask=None):
        if exec_type in ["prefill", "sa_prefill"]:
            y = self.prefill(hidden_states, position_embeddings)
        elif exec_type == "sa_decoding":
            y = self.decoding(hidden_states, position_embeddings, cache_lens, K_Cache=None, V_Cache=None)
        elif exec_type in ["decoding", "ca_decoding", "ca_prefill"]:
            y = self.decoding(hidden_states, position_embeddings, cache_lens, k_cache, v_cache, llm_kv_len)
        elif exec_type in ["sa_tree_decoding"]:
            y = self.tree_decoding(hidden_states, position_embeddings, cache_lens, None, None, llm_kv_len, tree_mask)
        elif exec_type in ["ca_tree_decoding"]:
            y = self.tree_decoding(hidden_states, position_embeddings, cache_lens, k_cache, v_cache, llm_kv_len, tree_mask)
        else:
            raise ValueError(f"Unknown exec_type: {exec_type}")
        return y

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
        attn_output = flash_attn_func(query_states, key_states, value_states, window_size=(512, -1), causal=True)
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        self.range_indices = self.range_indices.to(self.K_Cache.device)
        attn_output = self.o_proj(attn_output)
        return attn_output

    def decoding(self, hidden_states, position_embeddings, cache_lens, K_Cache, V_Cache, llm_kv_len=None):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        if K_Cache is None:
            attn_output = flash_attn_with_kvcache(
                query_states, self.K_Cache, self.V_Cache, key_states, value_states,
                window_size=(512, -1), causal=True, cache_seqlens=cache_lens.int(),
            )
        else:
            attn_output = flash_attn_with_kvcache(
                query_states, K_Cache, V_Cache, causal=True, cache_seqlens=llm_kv_len.int(),
            )
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        return attn_output

    def tree_decoding(self, hidden_states, position_embeddings, cache_lens, K_Cache, V_Cache, llm_kv_len=None, tree_mask=None):
        bsz, q_len, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        if K_Cache is not None:
            attn_output = flash_attn_with_kvcache(query_states, K_Cache, V_Cache, causal=False, cache_seqlens=llm_kv_len.int())
        else:
            prefix_o, prefix_lse = flash_attn_with_kvcache(
                query_states, self.K_Cache, self.V_Cache,
                window_size=(512, -1), cache_seqlens=cache_lens,
                return_softmax_lse=True,
            )
            current_out, weight = self.triton_tree_part_fwd(query_states, key_states, value_states, tree_mask, cache_lens, prefix_lse, bsz, q_len)
            attn_output = prefix_o.to(torch.float32) * weight + current_out * (1 - weight)

        attn_output = attn_output.view(bsz, q_len, self.hidden_size).to(hidden_states.dtype)
        attn_output = self.o_proj(attn_output)
        return attn_output

    def triton_tree_part_fwd(self, query_states, key_states, value_states, tree_mask, cache_lens, prefix_lse, bsz, q_len):
        _, current_kv_len, all_kv_len = tree_mask.size()
        range_indices = cache_lens.unsqueeze(-1) + self.range_indices[all_kv_len - current_kv_len: all_kv_len].unsqueeze(0)
        bsz_indices = self.range_indices[:bsz].unsqueeze(-1)
        self.K_Cache[bsz_indices, range_indices] = key_states
        self.V_Cache[bsz_indices, range_indices] = value_states

        all_cache_indices = cache_lens.unsqueeze(-1) + self.range_indices[0:all_kv_len].unsqueeze(0)
        key_states = self.K_Cache[bsz_indices, all_cache_indices]
        value_states = self.V_Cache[bsz_indices, all_cache_indices]
        current_out, current_lse = tree_attention(
            query_states.permute(0, 2, 1, 3),
            key_states.permute(0, 2, 1, 3),
            value_states.permute(0, 2, 1, 3),
            tree_mask,
        )
        weight = torch.nn.functional.sigmoid(prefix_lse - current_lse)
        current_out = current_out.transpose(1, 2)
        weight = weight.transpose(1, 2).unsqueeze(-1)
        return current_out, weight


class Qwen2GlideDecoderLayer(PreTrainedModel):
    """Single-layer GLIDE draft model for Qwen2."""
    config_class = Qwen2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["GlideAttention", "Qwen2MLP", "Qwen2RMSNorm"]
    _supports_flash_attn_2 = True

    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.hidden_size = config.hidden_size
        self.layer_idx = 0
        self.self_attn = GlideAttention(config, self.layer_idx)
        self.cross_attn = GlideAttention(config, self.layer_idx)
        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_self_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_cross_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.config = config

    def set_max_gen_len(self, max_gen_len: int) -> None:
        self.self_attn.max_len = max_gen_len

    def forward(self, hidden_states, position_embeddings, llm_kv, cache_lens=None, exec_type=None, llm_kv_len=None, tree_mask=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            cache_lens=cache_lens, exec_type="sa_" + exec_type, tree_mask=tree_mask,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_self_attention_layernorm(hidden_states)
        hidden_states = self.cross_attn(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            cache_lens=cache_lens, exec_type="ca_" + exec_type,
            k_cache=llm_kv[0], v_cache=llm_kv[1], llm_kv_len=llm_kv_len, tree_mask=tree_mask,
        )
        hidden_states += residual

        residual = hidden_states
        hidden_states = self.post_cross_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states += residual
        return hidden_states


class Qwen2Glide(Qwen2ForCausalLM):
    """
    Qwen2Glide: Target Qwen2 LLM + GLIDE draft model for speculative decoding.

    Supports the same three generation methods as LlamaGlide.
    """

    def __init__(self, config: Qwen2Config, target_model_path: str, glide_path: Optional[str] = None):
        super().__init__(config)
        model = Qwen2ForCausalLM.from_pretrained(target_model_path, torch_dtype=torch.float16, device_map="auto")
        self.model = model.model
        self.lm_head = model.lm_head
        if glide_path is None:
            self.glide = Qwen2GlideDecoderLayer(config)
        else:
            self.glide = Qwen2GlideDecoderLayer.from_pretrained(glide_path, torch_dtype=torch.float16, device_map="auto")

        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.lm_head.parameters():
            param.requires_grad = False
        for param in self.glide.parameters():
            param.requires_grad = True
        self.post_init()

    def vanilla_generate(self, input_ids, prompt_length, max_gen_len=64, eos_id=151645):
        """Standard autoregressive decoding (baseline)."""
        assert input_ids is not None
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len))
        self.set_max_gen_len(max_gen_len)

        cache_lens = input_ids.new_zeros((bsz,)).int()
        hidden_states = self.model.forward(input_ids, exec_type="prefill").last_hidden_state
        input_len = prompt_length
        output_ids[:, 0] = self.lm_head(hidden_states[range(bsz), input_len - 1, :]).argmax(dim=-1)
        cache_lens += input_len
        num = 0

        torch.cuda.synchronize()
        start_time = time.time()

        for _ in range(1, max_gen_len):
            input_token = output_ids[range(bsz), cache_lens - input_len].view(bsz, -1)
            hidden_states = self.model.forward(input_token, cache_lens=cache_lens.clone(), exec_type="decoding").last_hidden_state
            llm_output = self.lm_head(hidden_states[:, -1, :]).argmax(dim=-1)
            cache_lens += 1
            num += bsz
            output_ids[range(bsz), cache_lens - input_len] = llm_output.view(-1)
            if (output_ids.eq(self.config.eos_token_id)).any():
                break

        torch.cuda.synchronize()
        return output_ids, num, time.time() - start_time

    def tree_spec_generate(self, input_ids, prompt_length, tree_shape=None, max_gen_len=64, eos_id=151645, temperature=0.0):
        """Tree-structured speculative decoding (recommended for max throughput)."""
        assert input_ids is not None
        if not hasattr(self, "range_tensor"):
            self.range_tensor = torch.arange(0, 1024)[None, :].to(input_ids.device)
            self.reverse_range_tensor = torch.arange(-1024, -32 + 1).unsqueeze(0).to(input_ids.device)
            self.oned_range_tensor = torch.arange(0, 1024).to(input_ids.device)
            self.diag_matrix = input_ids.new_zeros((1024, 1024))[None, :, :]
            self.diag_matrix[:, range(1024), range(1024)] = 1

        self.set_max_gen_len(max_gen_len + 256)
        self.glide.set_max_gen_len(max_gen_len + 256)

        if tree_shape is None:
            cand_num_per_step = [4, 16, 16, 16, 16]
        else:
            cand_num_per_step = tree_shape
        acc_num_per_step = [1] + [0 for _ in range(len(cand_num_per_step))]
        for i in range(1, len(cand_num_per_step) + 1):
            acc_num_per_step[i] = acc_num_per_step[i - 1] + cand_num_per_step[i - 1]

        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len)).fill_(eos_id)
        spec_mask = input_ids.new_zeros((bsz, max_gen_len))

        input_len = prompt_length
        cache_lens = input_ids.new_zeros((bsz,)).int()
        target_cache_lens_for_draft = input_ids.new_zeros((bsz,)).int()
        draft_cache_lens = input_ids.new_zeros((bsz,)).int()
        count = 0
        num = 0

        hidden_states = self.model.forward(input_ids, exec_type="prefill")["last_hidden_state"]
        output_prob = self.lm_head(hidden_states[range(bsz), input_len - 1, ...])
        output_ids[:, 0] = output_prob.argmax(dim=-1)
        num += bsz
        cache_lens += input_len
        target_cache_lens_for_draft += input_len
        draft_cache_lens += input_len
        vocab_size = output_prob.size(-1)
        all_spec = output_ids.new_zeros((bsz, sum(cand_num_per_step) + 1))
        all_spec[:, 0] = output_ids[:, 0]
        spec_logits = output_ids.new_zeros((bsz, sum(cand_num_per_step) + 1, vocab_size), dtype=torch.float32)
        spec_logits[:, 0] = output_prob

        position_ids = torch.arange(0, input_ids.size(1))[None, :].to(input_ids.device)
        hidden_states = self.model.embed_tokens(input_ids)
        position_embeddings = self.model.rotary_emb(hidden_states, position_ids)
        self.glide(
            hidden_states=hidden_states, position_embeddings=position_embeddings,
            llm_kv=(self.model.layers[-1].self_attn.K_Cache, self.model.layers[-1].self_attn.V_Cache),
            cache_lens=draft_cache_lens.clone(), llm_kv_len=target_cache_lens_for_draft.clone(), exec_type="prefill",
        )

        gamma = len(cand_num_per_step)
        acc_ids = output_ids[:, 0].unsqueeze(-1)
        acc_num = acc_ids.ne(self.config.pad_token_id).sum(dim=-1)

        tree_mask = input_ids.new_zeros(bsz, sum(cand_num_per_step) + 1, sum(cand_num_per_step) + 1)
        tree_mask[:, :, 0] = 1
        diag_one = input_ids.new_zeros(bsz, sum(cand_num_per_step) + 1, sum(cand_num_per_step) + 1)
        diag_one[:, range(tree_mask.size(1)), range(tree_mask.size(1))] = 1
        father_index = tree_mask.new_zeros((bsz, sum(cand_num_per_step) + 1))
        history_logp_sum = tree_mask.new_zeros((bsz, sum(cand_num_per_step) + 1), dtype=torch.float32)

        torch.cuda.synchronize()
        start_time = time.time()

        for out_index in range(1, max_gen_len):
            temp_input_len = acc_num
            father_index.zero_()
            history_logp_sum.zero_()

            pred_num = cand_num_per_step[0]
            hidden_states = self.model.embed_tokens(acc_ids)
            position_ids = torch.arange(0, acc_ids.size(1), device=input_ids.device)[None, :] + draft_cache_lens[:, None]
            position_embeddings = self.model.rotary_emb(hidden_states, position_ids)

            hidden_states = self.glide(
                hidden_states=hidden_states, position_embeddings=position_embeddings,
                llm_kv=(self.model.layers[-1].self_attn.K_Cache, self.model.layers[-1].self_attn.V_Cache),
                cache_lens=draft_cache_lens.clone(), llm_kv_len=target_cache_lens_for_draft.clone(),
                exec_type="decoding",
            )

            draft_cache_lens += temp_input_len - 1
            current_logp = self.lm_head(hidden_states[range(bsz), temp_input_len - 1, :]).view(bsz, -1).float().log_softmax(dim=-1)
            topk_logp, pred_ids = current_logp.topk(dim=-1, k=pred_num, largest=True, sorted=True)

            tree_mask[:, 1:acc_num_per_step[1]] += diag_one[:, 1:acc_num_per_step[1]]
            current_tree_mask = tree_mask[:, 1:acc_num_per_step[1], :acc_num_per_step[1]]
            all_spec[:, 1:acc_num_per_step[1]] = pred_ids
            spec_logits[:, 0] = current_logp
            history_logp_sum[:, 1:acc_num_per_step[1]] = topk_logp

            for micro_step in range(1, gamma):
                pred_num = cand_num_per_step[micro_step]
                hidden_states = self.model.embed_tokens(all_spec[:, acc_num_per_step[micro_step - 1]:acc_num_per_step[micro_step]])
                position_ids = draft_cache_lens[:, None] + current_tree_mask.sum(dim=-1) - 1
                position_embeddings = self.model.rotary_emb(hidden_states, position_ids)

                hidden_states = self.glide(
                    hidden_states=hidden_states, position_embeddings=position_embeddings,
                    llm_kv=(self.model.layers[-1].self_attn.K_Cache, self.model.layers[-1].self_attn.V_Cache),
                    cache_lens=draft_cache_lens.clone(), llm_kv_len=target_cache_lens_for_draft.clone(),
                    exec_type="tree_decoding", tree_mask=current_tree_mask,
                )

                current_logp = self.lm_head(hidden_states).float().log_softmax(dim=-1)
                current_logp_sum = current_logp + history_logp_sum[:, acc_num_per_step[micro_step - 1]:acc_num_per_step[micro_step], None]

                topk_logp_sum, topk_indices_flat = current_logp_sum.view(bsz, -1).topk(dim=-1, k=pred_num)
                father_ids = topk_indices_flat.view(bsz, pred_num) // vocab_size + acc_num_per_step[micro_step - 1]
                pred_ids = topk_indices_flat.view(bsz, pred_num) % vocab_size

                for i in range(bsz):
                    tree_mask[i, acc_num_per_step[micro_step]:acc_num_per_step[micro_step + 1]] = \
                        tree_mask[i, father_ids[i]] + diag_one[i, acc_num_per_step[micro_step]:acc_num_per_step[micro_step + 1]]
                current_tree_mask = tree_mask[:, acc_num_per_step[micro_step]:acc_num_per_step[micro_step + 1], :acc_num_per_step[micro_step + 1]]
                all_spec[:, acc_num_per_step[micro_step]:acc_num_per_step[micro_step + 1]] = pred_ids
                spec_logits[:, acc_num_per_step[micro_step - 1]:acc_num_per_step[micro_step]] = current_logp
                history_logp_sum[:, acc_num_per_step[micro_step]:acc_num_per_step[micro_step + 1]] = topk_logp_sum.view(bsz, pred_num)

            draft_cache_lens += 1
            veri_spec = tree_mask.new_zeros((bsz, sum(cand_num_per_step) + gamma + 1))
            veri_spec[:, :acc_ids.size(1)] = acc_ids
            for i in range(bsz):
                veri_spec[i, temp_input_len[i]:temp_input_len[i] + sum(cand_num_per_step)] = all_spec[i, 1:sum(cand_num_per_step) + 1]
            new_tree_mask = tree_mask.new_ones((bsz, veri_spec.size(1), veri_spec.size(1)))
            for i in range(bsz):
                new_tree_mask[i, temp_input_len[i]:temp_input_len[i] + sum(cand_num_per_step), temp_input_len[i]:temp_input_len[i] + sum(cand_num_per_step)] = tree_mask[i, 1:, 1:]
            new_tree_mask = torch.tril(new_tree_mask)
            hidden_states = self.model.forward(veri_spec, cache_lens=cache_lens.clone(), exec_type="tree_decoding", tree_mask=new_tree_mask)["last_hidden_state"]
            new_hidden_states = hidden_states.new_zeros((bsz, sum(cand_num_per_step) + 1, hidden_states.shape[-1]))
            for i in range(bsz):
                new_hidden_states[i, :sum(cand_num_per_step) + 1] = hidden_states[i, temp_input_len[i] - 1:temp_input_len[i] + sum(cand_num_per_step)]
            llm_logits = self.lm_head(new_hidden_states)

            if temperature > 0:
                cache_lens += temp_input_len - 1
                acc_ids, acc_num = self.verify_stochastic(all_spec, tree_mask, llm_logits, spec_logits, temperature)
                output_ids[self.oned_range_tensor[:bsz, None], (cache_lens - input_len).unsqueeze(1) + self.oned_range_tensor[:acc_ids.size(-1)]] = acc_ids
            else:
                cache_lens += temp_input_len - 1
                all_llm_pred = llm_logits.argmax(dim=-1)
                acc_ids, acc_num, double_input = self.tree_verification(all_spec, all_llm_pred, tree_mask, cache_lens, non_leaf_len=acc_num_per_step[-2])
                cache_lens += 1
                output_ids[self.oned_range_tensor[:bsz, None], (cache_lens - input_len).unsqueeze(1) + self.oned_range_tensor[:acc_ids.size(-1)]] = acc_ids

            target_cache_lens_for_draft += acc_num
            count += (acc_num - 1).sum()
            num += bsz
            tree_mask.fill_(0)
            tree_mask[:, :, 0] = 1
            all_spec.fill_(0)
            all_spec[:, 0] = acc_ids[range(bsz), acc_num - 1]

            if (cache_lens + acc_num - input_len).max() + gamma + 2 > output_ids.size(1):
                break
            if (output_ids.eq(self.config.eos_token_id)).any():
                break

        torch.cuda.synchronize()
        return output_ids, count, num, time.time() - start_time, spec_mask

    @torch.compile
    def tree_verification(self, input_ids, output_ids, tree_mask, cache_lens, non_leaf_len):
        """Greedy tree verification."""
        bsz, fseqlen, _ = tree_mask.size()
        father_index = ((tree_mask - self.diag_matrix[:, :fseqlen, :fseqlen]) * self.range_tensor[:, :fseqlen].unsqueeze(1)).argmax(dim=-1)

        verify = output_ids.gather(1, father_index).eq(input_ids)
        verify[:, 0] = True
        masked_verify = tree_mask * verify[:, None, :]
        final_verify = masked_verify.sum(dim=-1).eq(tree_mask.sum(dim=-1))

        last_select_index = (final_verify * self.range_tensor[:, :final_verify.size(1)]).argmax(dim=-1)
        double_input = (last_select_index >= non_leaf_len)
        select_mask = tree_mask[self.range_tensor[0, :bsz], last_select_index, :]
        acc_num = select_mask.sum(dim=-1)
        acc_max_num = acc_num.max()

        index_mapping = select_mask * self.reverse_range_tensor[:, :final_verify.size(1)]
        index_mapping = torch.argsort(index_mapping, dim=-1)[:, :acc_max_num]
        acc_ids = output_ids.gather(dim=-1, index=index_mapping)

        bsz_index = self.oned_range_tensor[:bsz, None]
        seq_offset = self.oned_range_tensor[:fseqlen]
        seq_index = cache_lens.unsqueeze(1) + seq_offset
        change_len = index_mapping.size(-1)
        change_index = cache_lens.unsqueeze(1) + self.oned_range_tensor[:change_len]

        layer = self.model.layers[-1]
        last_turn_key_cache = layer.self_attn.K_Cache[bsz_index, seq_index].view(bsz, fseqlen, layer.self_attn.num_key_value_heads, layer.self_attn.head_dim)
        last_turn_value_cache = layer.self_attn.V_Cache[bsz_index, seq_index].view(bsz, fseqlen, layer.self_attn.num_key_value_heads, layer.self_attn.head_dim)
        layer.self_attn.K_Cache[bsz_index, change_index] = last_turn_key_cache[bsz_index, index_mapping]
        layer.self_attn.V_Cache[bsz_index, change_index] = last_turn_value_cache[bsz_index, index_mapping]

        return acc_ids, acc_num, double_input.int()

    @torch.compile
    def verify_stochastic(self, input_ids, tree_mask, p_llm, p_ssm, temperature):
        """Stochastic tree verification."""
        bsz, fseqlen, _ = tree_mask.size()
        p_llm = F.softmax(p_llm / temperature, dim=-1)
        p_ssm = F.softmax(p_ssm / temperature, dim=-1)

        father_index = (
            (tree_mask - self.diag_matrix[:, :fseqlen, :fseqlen])
            * self.range_tensor[:, :fseqlen].unsqueeze(1)
        ).argmax(dim=-1)

        acc_ids = input_ids.new_zeros((bsz, tree_mask.sum(-1).max() + 1))
        acc_num = input_ids.new_zeros(bsz)

        for b in range(bsz):
            verified_tokens = []
            current_node = 0
            verified_tokens.append(input_ids[b, current_node])

            while True:
                children = [u for u in range(fseqlen) if u != current_node and father_index[b, u] == current_node]
                if not children:
                    break

                candidate_children = children[:]
                chosen_child = None
                while candidate_children:
                    s = random.choice(candidate_children)
                    r = random.random()
                    eps = 1e-9
                    ratio = (p_llm[b, current_node, s] + eps) / (p_ssm[b, current_node, s] + eps)
                    if r <= ratio:
                        verified_tokens.append(input_ids[b, s])
                        current_node = s
                        chosen_child = s
                        break
                    else:
                        candidate_children.remove(s)
                        p_llm[b, current_node, :] = torch.clamp(p_llm[b, current_node, :] - p_ssm[b, current_node, :], min=0)
                        denom = p_llm[b, current_node, :].sum()
                        if denom > 0:
                            p_llm[b, current_node, :] /= denom

                if chosen_child is None:
                    break

            new_node = torch.multinomial(p_llm[b, current_node, :], num_samples=1).item()
            verified_tokens.append(new_node)
            acc_num[b] = len(verified_tokens)
            for i, tok in enumerate(verified_tokens):
                acc_ids[b, i] = tok

        return acc_ids, acc_num

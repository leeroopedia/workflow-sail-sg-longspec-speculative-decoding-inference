"""Model implementations for LongSpec speculative decoding inference."""

from src.models.llama_target import LlamaForCausalLM
from src.models.qwen2_target import Qwen2ForCausalLM
from src.models.llama_glide import LlamaGlide
from src.models.qwen2_glide import Qwen2Glide

__all__ = [
    "LlamaForCausalLM",
    "Qwen2ForCausalLM",
    "LlamaGlide",
    "Qwen2Glide",
]

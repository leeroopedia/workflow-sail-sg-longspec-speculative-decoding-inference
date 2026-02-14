"""Custom Triton kernels for tree-structured attention."""

from src.kernels.triton_tree_attn import attention as tree_attention

__all__ = ["tree_attention"]

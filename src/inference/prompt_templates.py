"""
Prompt templates for different benchmark tasks and model families.

This module provides task-specific prompt templates for:
- LongBench tasks (Llama models): gov_report, qmsum, multi_news, lcc, repobench-p
- AIME tasks (Qwen2 models): Math problem solving with chain-of-thought
"""

from typing import Dict

# LongBench task templates (Llama chat format)
LONGBENCH_TEMPLATES: Dict[str, str] = {
    "gov_report": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nYou are given a report by a government agency. Write a one-page summary of the report.\n\n"
        "Report:\n{context}\n\nNow, write a one-page summary of the report.</s>\n"
        "<s>assistant\nSummary:"
    ),
    "qmsum": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nYou are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\n"
        "Now, answer the query based on the above meeting transcript in one or more sentences.\n\n"
        "Query: {input}</s>\n"
        "<s>assistant\nAnswer:"
    ),
    "multi_news": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nYou are given several news passages. Write a one-page summary of all news. \n\n"
        "News:\n{context}\n\nNow, write a one-page summary of all the news.</s>\n"
        "<s>assistant\nSummary:"
    ),
    "lcc": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nPlease complete the code given below. \n{context}Now, complete the code given.</s>\n"
        "<s>assistant\n"
    ),
    "repobench-p": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nPlease complete the code given below. \n{context}Now, complete the code given.</s>\n"
        "<s>assistant\n"
    ),
}

# Qwen2 chat template for AIME math problems
QWEN2_AIME_TEMPLATE = (
    "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n"
    "<|im_start|>user\n{problem}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Model name to HuggingFace path mapping
MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "vicuna7b": {
        "target": "lmsys/vicuna-7b-v1.5-16k",
        "draft": "sail/longspec-vicuna-7b-v1.5-16k",
    },
    "vicuna13b": {
        "target": "lmsys/vicuna-13b-v1.5-16k",
        "draft": "sail/longspec-vicuna-13b-v1.5-16k",
    },
    "longchat7b": {
        "target": "lmsys/longchat-7b-v1.5-32k",
        "draft": "sail/longspec-longchat-7b-v1.5-32k",
    },
    "longchat13b": {
        "target": "lmsys/longchat-13b-16k",
        "draft": "sail/longspec-longchat-13b-16k",
    },
    "llama8b": {
        "target": "gradientai/Llama-3-8B-Instruct-262k",
        "draft": "sail/longspec-Llama-3-8B-Instruct-262k",
    },
    "qwq": {
        "target": "Qwen/QwQ-32B-Preview",
        "draft": "sail/longspec-QwQ-32B-Preview",
    },
}

# Maximum context lengths per model (minus generation headroom)
CONTEXT_LENGTHS: Dict[str, int] = {
    "longchat7b": 32768 - 2000,
    "longchat13b": 16384 - 2000,
    "vicuna7b": 16384 - 2000,
    "vicuna13b": 16384 - 2000,
    "llama8b": 262000 - 2000,
    "qwq": 32768 - 2000,
}

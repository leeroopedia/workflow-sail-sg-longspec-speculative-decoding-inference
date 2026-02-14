# LongSpec Speculative Decoding Inference

> Accelerate LLM text generation 2-3x using tree-structured speculative decoding with GLIDE draft models.

## Overview

### What is this?

LongSpec speeds up large language model inference by using a lightweight "draft" model to predict what the full model would generate. Instead of running the expensive target model for every single token, the draft model proposes multiple candidates at once, and the target model verifies them in a single pass. This produces identical output to standard generation but significantly faster.

### Why use this?

Standard autoregressive LLM inference is slow because it generates one token at a time, each requiring a full forward pass through billions of parameters. LongSpec's GLIDE draft model solves this by:

- **Proposing multiple tokens simultaneously** using a tree of candidate continuations
- **Verifying the entire tree in one pass** via a custom Triton attention kernel
- **Using constant memory** regardless of context length (the draft model uses sliding-window KV cache)
- **Guaranteeing lossless output** -- the distribution is mathematically identical to standard decoding

Without this, you'd need to either accept slow token-by-token generation or use approximate methods that sacrifice output quality.

### When to use this?

Use this workflow when you:

- Have a trained LongSpec GLIDE draft model for your target LLM
- Need to generate text from large models (7B-32B parameters) with reduced latency
- Are working with long contexts (16k-262k tokens) where traditional draft models run out of memory
- Want lossless acceleration (output identical to standard autoregressive decoding)

**Example use cases:**

- Long document summarization with Vicuna/Llama models
- Code completion on large repository contexts
- Math reasoning with Qwen2/QwQ models
- Benchmarking speculative decoding throughput on LongBench tasks

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (80GB VRAM recommended for 32B models, 24GB+ for 7B models)
- CUDA 11.8+ with compatible drivers

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sail-sg-longspec-speculative-decoding-inference.git
cd workflow-sail-sg-longspec-speculative-decoding-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run tree speculative decoding on a custom prompt (recommended method)
python scripts/run_inference.py \
    --model_name vicuna7b \
    --method tree \
    --prompt "Explain quantum computing in simple terms."

# Run LongBench evaluation
python scripts/run_longbench.py \
    --model_name vicuna7b \
    --method tree \
    --task lcc \
    --data_path_prefix ./data/long-bench

# Run AIME math benchmark with QwQ model
python scripts/run_aime.py \
    --method tree \
    --id_min 60 \
    --id_max 60
```

---

## Project Structure

```
workflow-sail-sg-longspec-speculative-decoding-inference/
├── README.md
├── requirements.txt
├── config/
│   └── serving_config.yaml        # Default inference parameters
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── llama_target.py        # Llama target model with multi-mode attention
│   │   ├── qwen2_target.py        # Qwen2 target model with multi-mode attention
│   │   ├── llama_glide.py         # LlamaGlide: target + GLIDE draft for inference
│   │   └── qwen2_glide.py         # Qwen2Glide: target + GLIDE draft for inference
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── pipeline.py            # High-level inference pipeline
│   │   └── prompt_templates.py    # Task templates and model registry
│   └── kernels/
│       ├── __init__.py
│       └── triton_tree_attn.py    # Triton tree attention kernel
├── scripts/
│   ├── run_inference.py           # Single-prompt inference entry point
│   ├── run_longbench.py           # LongBench benchmark entry point
│   └── run_aime.py                # AIME math benchmark entry point
└── .gitignore
```

**Why this structure?**

This is an inference/serving workflow, so the code is organized by responsibility:

- `src/models/` separates the target LLMs from the GLIDE draft models, and Llama from Qwen2 variants
- `src/inference/` contains the pipeline orchestration and prompt formatting, decoupled from model internals
- `src/kernels/` isolates the custom Triton kernel, which is a self-contained GPU compute component
- `scripts/` provides clear entry points for different use cases (single prompt, LongBench, AIME)
- `config/` holds default parameters that can be overridden via CLI

---

## Configuration

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_name` | Model to use (vicuna7b, vicuna13b, longchat7b, longchat13b, llama8b, qwq) | `vicuna7b` |
| `--method` | Generation method: `vanilla`, `seq`, or `tree` | `tree` |
| `--max_gen_len` | Maximum tokens to generate | `1024` |
| `--temperature` | Sampling temperature (0.0 = greedy) | `0.0` |
| `--gamma` | Draft tokens per step (sequential method) | `4` |
| `--tree_shape` | Branching factors per tree level | `4 16 16 16 16` |

### Generation Methods

| Method | Description | Speed | Use Case |
|--------|-------------|-------|----------|
| `vanilla` | Standard autoregressive decoding | 1x (baseline) | Correctness verification |
| `seq` | Sequential speculative decoding | ~1.5-2x | Simple setup |
| `tree` | Tree-structured speculative decoding | ~2-3x | Production use (recommended) |

### Supported Models

| Name | Target Model | Draft Model | Context |
|------|-------------|-------------|---------|
| `vicuna7b` | lmsys/vicuna-7b-v1.5-16k | sail/longspec-vicuna-7b-v1.5-16k | 16k |
| `vicuna13b` | lmsys/vicuna-13b-v1.5-16k | sail/longspec-vicuna-13b-v1.5-16k | 16k |
| `longchat7b` | lmsys/longchat-7b-v1.5-32k | sail/longspec-longchat-7b-v1.5-32k | 32k |
| `longchat13b` | lmsys/longchat-13b-16k | sail/longspec-longchat-13b-16k | 16k |
| `llama8b` | gradientai/Llama-3-8B-Instruct-262k | sail/longspec-Llama-3-8B-Instruct-262k | 262k |
| `qwq` | Qwen/QwQ-32B-Preview | sail/longspec-QwQ-32B-Preview | 32k |

---

## Detailed Usage

### Step-by-Step Guide

**1. Model Loading**

The pipeline loads the target LLM and GLIDE draft model from HuggingFace. The target model weights are frozen; only the single-layer GLIDE draft model is active during inference.

```python
from src.inference.pipeline import InferencePipeline

pipeline = InferencePipeline(model_name="vicuna7b", method="tree")
pipeline.load_model()
```

**2. Input Preparation**

Prompts are formatted according to the model's chat template and tokenized:

```python
# For LongBench benchmarks
meta_prompts = pipeline.prepare_longbench_inputs(
    task="gov_report",
    data_path_prefix="./data/long-bench",
)

# For AIME math problems
meta_prompts = pipeline.prepare_aime_inputs(id_min=60, id_max=60)
```

**3. Generation**

The generation loop iterates: draft -> verify -> accept, until max tokens or EOS:

```python
results = pipeline.generate(meta_prompts, warmup=True)
print(f"Throughput: {results['throughput']:.1f} tok/s")
print(f"Acceptance rate: {results.get('acceptance_rate', 'N/A')}")
```

### How Tree Speculative Decoding Works

1. **Prefill**: The target LLM processes the full prompt, populating its KV cache
2. **Draft**: The GLIDE model generates a tree of candidate tokens using beam search at each depth level (branching factors from `--tree_shape`)
3. **Verify**: The target LLM verifies the entire tree in a single forward pass using the custom Triton tree attention kernel
4. **Accept**: Tokens matching the target model's predictions are accepted; generation resumes from the deepest accepted token
5. **Repeat** steps 2-4 until reaching `max_gen_len` or EOS

The tree shape `[4, 16, 16, 16, 16]` means: 4 candidates at depth 1, then 16 best paths selected at each subsequent depth, giving a 5-level speculation tree with 69 total candidate tokens verified per step.

### Advanced Options

```bash
# Use stochastic sampling (temperature > 0)
python scripts/run_inference.py \
    --model_name vicuna7b \
    --method tree \
    --temperature 0.7 \
    --prompt "Write a creative story about..."

# Custom tree shape for different speed/quality tradeoffs
python scripts/run_longbench.py \
    --tree_shape 2 8 8 8 \
    --task gov_report \
    --data_path_prefix ./data/long-bench

# Sequential speculative decoding with custom gamma
python scripts/run_longbench.py \
    --method seq \
    --gamma 6 \
    --task lcc \
    --data_path_prefix ./data/long-bench
```

---

## References

- [LongSpec Paper](https://arxiv.org/abs/2502.17421) - "LongSpec: Long-Context Speculative Decoding with GLIDE Draft Model"
- [LongSpec Repository](https://github.com/sail-sg/LongSpec) - Original implementation
- [HuggingFace Models](https://huggingface.co/sail) - Pretrained GLIDE draft model weights

---

## License

This project follows the license of the original [LongSpec repository](https://github.com/sail-sg/LongSpec).

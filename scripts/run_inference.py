#!/usr/bin/env python3
"""
Run LongSpec speculative decoding on a custom prompt.

Quick way to test speculative decoding inference with a single prompt
without requiring benchmark data files.

Usage:
    python scripts/run_inference.py --model_name vicuna7b --prompt "Summarize the following: ..."
    python scripts/run_inference.py --model_name qwq --method tree --prompt "Solve: What is 2+2?"
    python scripts/run_inference.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_name",
        default="vicuna7b",
        type=str,
        choices=["vicuna7b", "vicuna13b", "longchat7b", "longchat13b", "llama8b", "qwq"],
        help="Model to use (default: vicuna7b)",
    )
    parser.add_argument(
        "--method",
        default="tree",
        type=str,
        choices=["vanilla", "seq", "tree"],
        help="Inference method (default: tree)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Input prompt text",
    )
    parser.add_argument(
        "--max_gen_len",
        default=256,
        type=int,
        help="Maximum tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--temperature",
        default=0.0,
        type=float,
        help="Sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--gamma",
        default=4,
        type=int,
        help="Draft sequence length for seq method (default: 4)",
    )
    parser.add_argument(
        "--tree_shape",
        nargs="+",
        type=int,
        default=[4, 16, 16, 16, 16],
        help="Tree branching factors (default: 4 16 16 16 16)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoConfig, AutoTokenizer
    from src.inference.prompt_templates import MODEL_REGISTRY

    logger.info("LongSpec Speculative Decoding - Single Prompt Inference")
    logger.info("Model: %s | Method: %s", args.model_name, args.method)

    model_info = MODEL_REGISTRY[args.model_name]
    target_path = model_info["target"]
    draft_path = model_info["draft"]

    # Load config and tokenizer
    config = AutoConfig.from_pretrained(target_path)
    tokenizer = AutoTokenizer.from_pretrained(target_path)

    if args.model_name == "llama8b":
        config.pad_token_id = 128001
        config.eos_token_id = 128009
    elif args.model_name == "qwq":
        config.pad_token_id = 151643
        config.eos_token_id = 151645

    # Load model
    logger.info("Loading model...")
    if args.model_name == "qwq":
        from src.models.qwen2_glide import Qwen2Glide
        model = Qwen2Glide(config, target_path, draft_path)
    else:
        from src.models.llama_glide import LlamaGlide
        model = LlamaGlide(config, target_path, draft_path)

    # Tokenize input
    inputs = tokenizer(args.prompt, return_tensors="pt", padding=True, padding_side="right")
    input_ids = inputs["input_ids"].cuda()
    prompt_length = inputs["attention_mask"].sum(dim=-1).cuda()

    logger.info("Prompt length: %d tokens", prompt_length.item())
    logger.info("Generating with method=%s, max_gen_len=%d...", args.method, args.max_gen_len)

    # Generate
    with torch.inference_mode():
        if args.method == "vanilla":
            output_ids, num, elapsed = model.vanilla_generate(input_ids, prompt_length, args.max_gen_len)
            logger.info("Generated %d tokens in %.2f s (%.1f tok/s)", num, elapsed, num / elapsed if elapsed > 0 else 0)
        elif args.method == "seq":
            output_ids, count, num, elapsed, _ = model.spec_generate(
                input_ids, prompt_length, gamma=args.gamma,
                max_gen_len=args.max_gen_len, temperature=args.temperature,
            )
            total = count + num
            logger.info("Generated %d tokens in %.2f s (%.1f tok/s, acceptance=%.2f)",
                        total, elapsed, total / elapsed if elapsed > 0 else 0,
                        (count + num) / num if num > 0 else 0)
        elif args.method == "tree":
            output_ids, count, num, elapsed, _ = model.tree_spec_generate(
                input_ids, prompt_length, tree_shape=args.tree_shape,
                max_gen_len=args.max_gen_len, temperature=args.temperature,
            )
            total = count + num
            logger.info("Generated %d tokens in %.2f s (%.1f tok/s, acceptance=%.2f)",
                        total, elapsed, total / elapsed if elapsed > 0 else 0,
                        (count + num) / num if num > 0 else 0)

    # Decode and print
    output_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print("\n" + "=" * 60)
    print("OUTPUT")
    print("=" * 60)
    print(output_text)


if __name__ == "__main__":
    main()

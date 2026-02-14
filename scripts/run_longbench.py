#!/usr/bin/env python3
"""
Run LongSpec speculative decoding inference on LongBench tasks.

Evaluates text generation throughput across summarization and code completion
benchmarks using vanilla, sequential, or tree-structured speculative decoding.

Usage:
    python scripts/run_longbench.py --model_name vicuna7b --method tree --task lcc --data_path_prefix ./data/long-bench
    python scripts/run_longbench.py --model_name llama8b --method tree --task gov_report --data_path_prefix ./data/long-bench
    python scripts/run_longbench.py --help
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Add project root to path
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
        choices=["vicuna7b", "vicuna13b", "longchat7b", "longchat13b", "llama8b"],
        help="Model to use for inference (default: vicuna7b)",
    )
    parser.add_argument(
        "--method",
        default="tree",
        type=str,
        choices=["vanilla", "seq", "tree"],
        help="Inference method (default: tree)",
    )
    parser.add_argument(
        "--task",
        default="lcc",
        type=str,
        choices=["gov_report", "qmsum", "multi_news", "lcc", "repobench-p"],
        help="LongBench task to evaluate (default: lcc)",
    )
    parser.add_argument(
        "--data_path_prefix",
        type=str,
        required=True,
        help="Directory containing LongBench JSONL data files",
    )
    parser.add_argument(
        "--test_length",
        default=0,
        type=int,
        help="Number of test samples (0 = all, default: 0)",
    )
    parser.add_argument(
        "--max_gen_len",
        default=1024,
        type=int,
        help="Maximum tokens to generate (default: 1024)",
    )
    parser.add_argument(
        "--temperature",
        default=0.0,
        type=float,
        help="Sampling temperature, 0.0 for greedy (default: 0.0)",
    )
    parser.add_argument(
        "--gamma",
        default=4,
        type=int,
        help="Draft sequence length for sequential method (default: 4)",
    )
    parser.add_argument(
        "--tree_shape",
        nargs="+",
        type=int,
        default=[4, 16, 16, 16, 16],
        help="Tree branching factors (default: 4 16 16 16 16)",
    )
    parser.add_argument(
        "--results_dir",
        default="./results",
        type=str,
        help="Directory for output results (default: ./results)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("LongSpec Speculative Decoding Inference - LongBench")
    logger.info("Model: %s | Method: %s | Task: %s", args.model_name, args.method, args.task)

    from src.inference.pipeline import InferencePipeline

    # Initialize pipeline
    pipeline = InferencePipeline(
        model_name=args.model_name,
        method=args.method,
        max_gen_len=args.max_gen_len,
        temperature=args.temperature,
        gamma=args.gamma,
        tree_shape=args.tree_shape,
    )

    # Load model
    logger.info("Loading model...")
    pipeline.load_model()

    # Prepare inputs
    logger.info("Preparing %s inputs...", args.task)
    meta_prompts = pipeline.prepare_longbench_inputs(
        task=args.task,
        data_path_prefix=args.data_path_prefix,
        test_length=args.test_length,
    )

    if not meta_prompts:
        logger.error("No valid prompts found. Check data path and task.")
        sys.exit(1)

    # Run inference
    logger.info("Starting inference with %d prompts...", len(meta_prompts))
    results = pipeline.generate(meta_prompts)

    # Report results
    logger.info("=" * 60)
    logger.info("RESULTS")
    logger.info("=" * 60)
    logger.info("Model: %s", args.model_name)
    logger.info("Method: %s", args.method)
    logger.info("Task: %s", args.task)
    logger.info("Total tokens: %d", results["total_tokens"])
    logger.info("Total time: %.2f s", results["total_time"])
    if results.get("throughput"):
        logger.info("Throughput: %.1f tok/s", results["throughput"])
    if results.get("acceptance_rate"):
        logger.info("Acceptance rate: %.2f", results["acceptance_rate"])

    # Save results
    os.makedirs(args.results_dir, exist_ok=True)
    results_file = os.path.join(args.results_dir, f"longbench_{args.task}_{args.method}.json")
    save_data = {
        "model_name": args.model_name,
        "method": args.method,
        "task": args.task,
        "total_tokens": results["total_tokens"],
        "total_time": results["total_time"],
        "throughput": results.get("throughput", 0),
        "acceptance_rate": results.get("acceptance_rate", 0),
        "num_samples": len(meta_prompts),
    }
    with open(results_file, "w") as f:
        json.dump(save_data, f, indent=2)
    logger.info("Results saved to %s", results_file)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Run LongSpec speculative decoding inference on AIME math problems.

Uses the Qwen2 (QwQ) model with GLIDE draft for accelerated inference on
math reasoning tasks from the AIME validation set.

Usage:
    python scripts/run_aime.py --method tree --id_min 60 --id_max 60
    python scripts/run_aime.py --method vanilla --max_gen_len 200
    python scripts/run_aime.py --help
"""

import argparse
import json
import logging
import os
import sys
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
        default="qwq",
        type=str,
        choices=["qwq"],
        help="Model to use (default: qwq)",
    )
    parser.add_argument(
        "--method",
        default="tree",
        type=str,
        choices=["vanilla", "seq", "tree"],
        help="Inference method (default: tree)",
    )
    parser.add_argument(
        "--id_min",
        default=60,
        type=int,
        help="Minimum AIME problem ID (default: 60)",
    )
    parser.add_argument(
        "--id_max",
        default=60,
        type=int,
        help="Maximum AIME problem ID (default: 60)",
    )
    parser.add_argument(
        "--max_gen_len",
        default=200,
        type=int,
        help="Maximum tokens to generate (default: 200)",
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

    logger.info("LongSpec Speculative Decoding Inference - AIME")
    logger.info("Model: %s | Method: %s | ID range: %d-%d", args.model_name, args.method, args.id_min, args.id_max)

    from src.inference.pipeline import InferencePipeline

    pipeline = InferencePipeline(
        model_name=args.model_name,
        method=args.method,
        max_gen_len=args.max_gen_len,
        temperature=args.temperature,
        gamma=args.gamma,
        tree_shape=args.tree_shape,
    )

    logger.info("Loading model...")
    pipeline.load_model()

    logger.info("Preparing AIME inputs...")
    meta_prompts = pipeline.prepare_aime_inputs(id_min=args.id_min, id_max=args.id_max)

    if not meta_prompts:
        logger.error("No valid prompts found for ID range %d-%d", args.id_min, args.id_max)
        sys.exit(1)

    logger.info("Starting inference with %d prompts...", len(meta_prompts))
    results = pipeline.generate(meta_prompts)

    logger.info("=" * 60)
    logger.info("RESULTS")
    logger.info("=" * 60)
    logger.info("Model: %s", args.model_name)
    logger.info("Method: %s", args.method)
    logger.info("ID range: %d-%d", args.id_min, args.id_max)
    logger.info("Total tokens: %d", results["total_tokens"])
    logger.info("Total time: %.2f s", results["total_time"])
    if results.get("throughput"):
        logger.info("Throughput: %.1f tok/s", results["throughput"])
    if results.get("acceptance_rate"):
        logger.info("Acceptance rate: %.2f", results["acceptance_rate"])

    os.makedirs(args.results_dir, exist_ok=True)
    results_file = os.path.join(args.results_dir, f"aime_{args.method}_{args.id_min}-{args.id_max}.json")
    save_data = {
        "model_name": args.model_name,
        "method": args.method,
        "id_range": f"{args.id_min}-{args.id_max}",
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

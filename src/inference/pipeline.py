"""
Inference pipeline for LongSpec speculative decoding.

This module provides a high-level InferencePipeline class that orchestrates the
full inference workflow: model loading, input preparation, generation method
dispatch, and metrics collection.
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoConfig, AutoTokenizer

from src.inference.prompt_templates import (
    CONTEXT_LENGTHS,
    LONGBENCH_TEMPLATES,
    MODEL_REGISTRY,
    QWEN2_AIME_TEMPLATE,
)

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    High-level pipeline for LongSpec speculative decoding inference.

    Handles model loading, input preparation, generation dispatch,
    and metrics collection.
    """

    def __init__(
        self,
        model_name: str,
        method: str = "tree",
        max_gen_len: int = 1024,
        temperature: float = 0.0,
        gamma: int = 4,
        tree_shape: Optional[List[int]] = None,
    ):
        """
        Args:
            model_name: Key from MODEL_REGISTRY (e.g., "vicuna7b", "qwq").
            method: Generation method ("vanilla", "seq", "tree").
            max_gen_len: Maximum tokens to generate.
            temperature: Sampling temperature (0.0 = greedy).
            gamma: Draft sequence length for sequential method.
            tree_shape: Branching factors for tree method.
        """
        if model_name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Available: {list(MODEL_REGISTRY.keys())}"
            )

        self.model_name = model_name
        self.method = method
        self.max_gen_len = max_gen_len
        self.temperature = temperature
        self.gamma = gamma
        self.tree_shape = tree_shape or [4, 16, 16, 16, 16]

        self.model = None
        self.tokenizer = None
        self.context_length = CONTEXT_LENGTHS.get(model_name, 16384)

    def load_model(self) -> None:
        """Load target LLM + GLIDE draft model and tokenizer."""
        model_info = MODEL_REGISTRY[self.model_name]
        target_path = model_info["target"]
        draft_path = model_info["draft"]

        logger.info("Loading config from %s", target_path)
        config = AutoConfig.from_pretrained(target_path)

        # Model-specific config overrides
        if self.model_name == "llama8b":
            config.pad_token_id = 128001
            config.eos_token_id = 128009
        elif self.model_name == "qwq":
            config.pad_token_id = 151643
            config.eos_token_id = 151645

        logger.info("Loading tokenizer from %s", target_path)
        self.tokenizer = AutoTokenizer.from_pretrained(target_path)

        logger.info("Loading GLIDE model: target=%s, draft=%s", target_path, draft_path)
        if self.model_name == "qwq":
            from src.models.qwen2_glide import Qwen2Glide
            self.model = Qwen2Glide(config, target_path, draft_path)
        else:
            from src.models.llama_glide import LlamaGlide
            self.model = LlamaGlide(config, target_path, draft_path)

        logger.info("Model loaded successfully")

    def prepare_longbench_inputs(
        self,
        task: str,
        data_path_prefix: str,
        test_length: int = 0,
    ) -> List[Dict]:
        """
        Prepare inputs from LongBench benchmark data.

        Args:
            task: LongBench task name.
            data_path_prefix: Directory containing {task}.jsonl files.
            test_length: Number of samples to test (0 = all).

        Returns:
            List of prepared prompt dictionaries.
        """
        if task not in LONGBENCH_TEMPLATES:
            raise ValueError(f"Unknown task: {task}. Available: {list(LONGBENCH_TEMPLATES.keys())}")

        prompt_format = LONGBENCH_TEMPLATES[task]
        data_path = os.path.join(data_path_prefix, f"{task}.jsonl")

        logger.info("Loading data from %s", data_path)
        with open(data_path, "r") as f:
            data_task = [json.loads(line) for line in f.readlines()]

        meta_prompts = []
        for raw_data in data_task:
            prompt = prompt_format.format(**raw_data)
            a = self.tokenizer(prompt, return_tensors="pt", padding=True, padding_side="right")
            a_cuda = a["input_ids"].cuda()
            len_cuda = a["attention_mask"].sum(dim=-1).cuda()
            if 1200 < len_cuda <= self.context_length:
                meta_prompts.append({
                    "prompt": prompt,
                    "length": a["attention_mask"].sum(dim=-1).cuda(),
                    "input_ids": a_cuda,
                    "task": task,
                })

        if test_length == 0:
            test_length = len(meta_prompts)

        logger.info("Prepared %d prompts (using %d)", len(meta_prompts), test_length)
        return meta_prompts[:test_length]

    def prepare_aime_inputs(
        self,
        id_min: int = 60,
        id_max: int = 60,
    ) -> List[Dict]:
        """
        Prepare inputs from AIME math benchmark.

        Args:
            id_min: Minimum problem ID.
            id_max: Maximum problem ID.

        Returns:
            List of prepared prompt dictionaries.
        """
        from datasets import load_dataset

        logger.info("Loading AIME dataset (id range: %d-%d)", id_min, id_max)
        dataset = load_dataset("AI-MO/aimo-validation-aime")
        prompts = []
        for doc in dataset["train"]:
            if id_min <= int(doc["id"]) <= id_max:
                prompts.append(doc["problem"])

        meta_prompts = []
        for raw_data in prompts:
            prompt = QWEN2_AIME_TEMPLATE.format(problem=raw_data)
            a = self.tokenizer(prompt, return_tensors="pt", padding=True, padding_side="right")
            a_cuda = a["input_ids"].cuda()
            meta_prompts.append({
                "prompt": prompt,
                "length": a["attention_mask"].sum(dim=-1).cuda(),
                "input_ids": a_cuda,
            })

        logger.info("Prepared %d AIME prompts", len(meta_prompts))
        return meta_prompts

    def generate(
        self,
        meta_prompts: List[Dict],
        warmup: bool = True,
    ) -> Dict:
        """
        Run inference on prepared prompts.

        Args:
            meta_prompts: List of prompt dictionaries from prepare_* methods.
            warmup: Whether to run a warmup iteration for tree method.

        Returns:
            Dictionary with generation results and metrics.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        results = {
            "method": self.method,
            "model_name": self.model_name,
            "outputs": [],
            "total_tokens": 0,
            "total_time": 0.0,
            "accepted_tokens": 0,
            "verification_steps": 0,
        }

        with torch.inference_mode():
            # Warmup for tree method
            if warmup and self.method == "tree" and len(meta_prompts) > 0:
                logger.info("Running warmup iteration...")
                self._generate_single(meta_prompts[0])

            for i, meta_prompt in enumerate(meta_prompts):
                logger.info("Generating sample %d/%d", i + 1, len(meta_prompts))
                output = self._generate_single(meta_prompt)
                decoded = self.tokenizer.decode(output["output_ids"][0])
                results["outputs"].append(decoded)

                if "elapsed_time" in output:
                    results["total_time"] += output["elapsed_time"]
                if "num" in output:
                    results["verification_steps"] += output["num"]
                if "count" in output:
                    results["accepted_tokens"] += output["count"]
                    results["total_tokens"] += output["count"] + output["num"]
                elif "num" in output:
                    results["total_tokens"] += output["num"]

                # Log per-sample metrics
                if results["total_time"] > 0:
                    throughput = results["total_tokens"] / results["total_time"]
                    logger.info(
                        "Sample %d: tokens=%d, time=%.2fs, throughput=%.1f tok/s",
                        i + 1, output.get("num", 0), output.get("elapsed_time", 0), throughput,
                    )

        # Compute aggregate metrics
        if results["total_time"] > 0:
            results["throughput"] = results["total_tokens"] / results["total_time"]
        if results["verification_steps"] > 0 and results["accepted_tokens"] > 0:
            results["acceptance_rate"] = (
                (results["accepted_tokens"] + results["verification_steps"])
                / results["verification_steps"]
            )

        return results

    def _generate_single(self, meta_prompt: Dict) -> Dict:
        """Dispatch to the appropriate generation method."""
        if self.method == "vanilla":
            output_ids, num, elapsed_time = self.model.vanilla_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=self.max_gen_len,
            )
            return {"output_ids": output_ids, "num": num, "elapsed_time": elapsed_time}

        elif self.method == "seq":
            output_ids, count, num, elapsed_time, spec_mask = self.model.spec_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=self.max_gen_len,
                gamma=self.gamma,
                temperature=self.temperature,
            )
            return {"output_ids": output_ids, "count": count, "num": num, "elapsed_time": elapsed_time}

        elif self.method == "tree":
            output_ids, count, num, elapsed_time, spec_mask = self.model.tree_spec_generate(
                meta_prompt["input_ids"],
                prompt_length=meta_prompt["length"],
                max_gen_len=self.max_gen_len,
                tree_shape=self.tree_shape,
                temperature=self.temperature,
            )
            return {"output_ids": output_ids, "count": count, "num": num, "elapsed_time": elapsed_time}

        else:
            raise ValueError(f"Unknown method: {self.method}")

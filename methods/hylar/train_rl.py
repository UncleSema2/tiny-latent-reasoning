"""Train HyLaR with distributed DePO from an audited streaming dataset."""

import argparse
import hashlib
import importlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import transformers
from mathruler.grader import grade_answer
from openai import OpenAI
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from methods.hylar.checkpoint import load_checkpoint
from methods.hylar.export import export_policy
from methods.hylar.fingerprint import checkpoint_digest, processor_digest
from methods.hylar.optimizer import CompensatedAdamW
from methods.hylar.replay import CanvasReplay
from methods.hylar.rl_data import preprocessing_fingerprint
from methods.hylar.rl_loop import train_updates
from methods.hylar.state import TrainingState
from methods.hylar.train import dataset_factory_hash, load_dataset


def _synchronize_result(function, group):
    value, error = None, None
    try:
        value = function()
    except Exception as exc:  # noqa: BLE001 - prevent peer ranks hanging
        error = type(exc).__name__
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    if any(item is not None for item in errors):
        raise RuntimeError(f"Initialization failed on ranks: {errors}")
    return value


def build_judge_client(factory, *, output, rank):
    """Build an OpenAI-compatible judge client or a user-provided client."""
    if factory is None:
        return OpenAI()
    module, separator, function = factory.partition(":")
    if not separator or not module or not function:
        raise ValueError("Judge client factory must have the form module:function")
    return getattr(importlib.import_module(module), function)(output=output, rank=rank)


def _load_model(path, device, mesh, *, reference):
    model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        output_loading_info=True,
        local_files_only=True,
    )
    if (
        info["missing_keys"]
        or info["mismatched_keys"]
        or info["error_msgs"]
        or any(
            not key.startswith(("canvas_compressor.", "canvas_vision."))
            for key in info["unexpected_keys"]
        )
    ):
        raise ValueError("The SFT checkpoint did not load completely")
    model.to(device)
    if reference:
        model.requires_grad_(False)
    for layer in model.model.language_model.layers:
        fully_shard(layer, mesh=mesh)
    replay = fully_shard(CanvasReplay(model), mesh=mesh)
    if not reference:
        register_fsdp_forward_method(replay, "generate_rollout")
    return replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-factory", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--dataset-fingerprint", required=True)
    parser.add_argument("--row-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--judge-model", default="gpt-5")
    parser.add_argument("--fallback-model", default="gpt-6.1-sol")
    parser.add_argument(
        "--judge-client-factory",
        help="OpenAI-compatible client factory, module:function",
    )
    args = parser.parse_args()
    if args.row_count < 64 or args.checkpoint_every < 1:
        parser.error("The audited dataset must contain at least 64 rows")
    updates = args.updates if args.updates is not None else (args.row_count // 64) * 3
    if updates < 1 or len(args.dataset_fingerprint) != 64:
        parser.error(
            "A positive update count and SHA-256 dataset fingerprint are required"
        )
    if args.judge_client_factory is None and not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is required for the rule-first API judge")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    group = dist.new_group(backend="gloo")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world > 16 or 64 % world:
            raise ValueError("The GPU count must divide 64 and may not exceed 16")
        device = torch.device("cuda", local_rank)
        device_info = [None] * world
        dist.all_gather_object(
            device_info,
            {
                "name": torch.cuda.get_device_name(device),
                "capability": torch.cuda.get_device_capability(device),
            },
            group=group,
        )
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        random.seed(30 + rank)
        np.random.seed(30 + rank)
        torch.manual_seed(30 + rank)
        torch.cuda.manual_seed(30 + rank)

        def open_dataset():
            dataset = load_dataset(args.dataset_factory, args.data)
            if getattr(dataset, "fingerprint", None) != args.dataset_fingerprint:
                raise ValueError("Dataset manifest fingerprint does not match")
            if (
                getattr(dataset, "row_count", None) != args.row_count
                or len(dataset) != args.row_count
                or not hasattr(dataset, "__getitem__")
            ):
                raise ValueError("Dataset must expose the audited filtered row count")
            if getattr(dataset, "processor_fingerprint", None) != processor_digest(
                args.model_checkpoint
            ):
                raise ValueError("Dataset audit was made with a different processor")
            if (
                getattr(dataset, "preprocessing_fingerprint", None)
                != preprocessing_fingerprint()
            ):
                raise ValueError("Dataset audit used different prompt preprocessing")
            lock = Path(__file__).parent.parent.parent / "uv.lock"
            if (
                getattr(dataset, "audit_lock_fingerprint", None)
                != hashlib.sha256(lock.read_bytes()).hexdigest()
            ):
                raise ValueError("Dataset audit used different dependencies")
            if (
                getattr(dataset, "audit_transformers_version", None)
                != transformers.__version__
            ):
                raise ValueError("Dataset audit used a different Transformers version")
            return dataset

        dataset = _synchronize_result(open_dataset, group)
        reader_hash = _synchronize_result(
            lambda: (
                getattr(dataset, "reader_fingerprint", None)
                or dataset_factory_hash(args.dataset_factory)
            ),
            group,
        )
        judge_client_hash = _synchronize_result(
            lambda: (
                dataset_factory_hash(args.judge_client_factory)
                if args.judge_client_factory is not None
                else None
            ),
            group,
        )
        digests = [None]
        if rank == 0:
            try:
                digests[0] = (checkpoint_digest(args.model_checkpoint), None)
            except (OSError, ValueError) as error:
                digests[0] = (None, type(error).__name__)
        dist.broadcast_object_list(digests, src=0, group=group)
        if digests[0][1] is not None:
            raise ValueError(f"Invalid model checkpoint: {digests[0][1]}")
        code = Path(__file__).parent
        recipe = {
            "model_sha256": digests[0][0],
            "dataset_sha256": args.dataset_fingerprint,
            "dataset_reader_sha256": reader_hash,
            "dataset_factory": args.dataset_factory,
            "dataset_source": args.data,
            "row_count": args.row_count,
            "world_size": world,
            "updates": updates,
            "seed": 30,
            "checkpoint_every": args.checkpoint_every,
            "judge_model": args.judge_model,
            "paper_judge_model": "gpt-5",
            "judge_replacement": args.judge_model != "gpt-5",
            "fallback_model": args.fallback_model,
            "judge_client_factory": args.judge_client_factory,
            "judge_client_sha256": judge_client_hash,
            "batch_groups": 64,
            "rollouts": 8,
            "response_tokens": 2048,
            "canvas_tokens": 32,
            "learning_rate": 1e-6,
            "latent_clip": 0.05,
            "token_kl_coef": 0.01,
            "latent_kl_coef": 0.005,
            "max_image_pixels": 4000 * 28**2,
            "matmul_strict": True,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "devices": device_info,
            "transformers": transformers.__version__,
            "lock_sha256": hashlib.sha256(
                (code.parent.parent / "uv.lock").read_bytes()
            ).hexdigest(),
            "code_sha256": {
                file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                for file in sorted(code.glob("*.py"))
            },
        }
        state = TrainingState(recipe)
        recipes = [None] * world
        dist.all_gather_object(recipes, json.dumps(recipe, sort_keys=True), group=group)
        if len(set(recipes)) != 1:
            raise ValueError("Training recipes differ between ranks")

        def prepare_output():
            if (
                args.output.exists()
                and any(args.output.iterdir())
                and args.resume is None
            ):
                raise ValueError("Use an empty output directory or resume a checkpoint")
            args.output.mkdir(parents=True, exist_ok=True)

        if rank == 0:
            output_error = None
            try:
                prepare_output()
            except (OSError, ValueError) as error:
                output_error = type(error).__name__
            output_status = [output_error]
        else:
            output_status = [None]
        dist.broadcast_object_list(output_status, src=0, group=group)
        if output_status[0]:
            raise ValueError(f"Invalid output directory: {output_status[0]}")
        client = _synchronize_result(
            lambda: build_judge_client(
                args.judge_client_factory, output=args.output, rank=rank
            ),
            group,
        )
        if callable(getattr(dataset, "prefetch", None)):
            _synchronize_result(dataset.prefetch, group)
        processor = _synchronize_result(
            lambda: AutoProcessor.from_pretrained(
                args.model_checkpoint, local_files_only=True
            ),
            group,
        )
        processor.image_processor.size = {
            "shortest_edge": 128 * 28**2,
            "longest_edge": 4000 * 28**2,
        }
        mesh = init_device_mesh("cuda", (world,))
        policy = _synchronize_result(
            lambda: _load_model(args.model_checkpoint, device, mesh, reference=False),
            group,
        )
        reference = _synchronize_result(
            lambda: _load_model(args.model_checkpoint, device, mesh, reference=True),
            group,
        )
        config = policy.policy.config
        for field, token in (
            ("canvas_id", "<|canvas|>"),
            ("canvas_start_id", "<|canvas_start|>"),
            ("canvas_end_id", "<|canvas_end|>"),
        ):
            if getattr(
                config, field, None
            ) != processor.tokenizer.convert_tokens_to_ids(token):
                raise ValueError("Checkpoint canvas tokens do not match its tokenizer")
        optimizer = CompensatedAdamW(policy.parameters())
        if args.resume is not None:
            load_checkpoint(args.resume, policy, optimizer, state)
        audit_path = args.output / f"judge-rank-{rank}.jsonl"

        def audit(row, responses, records):
            payload = {
                "update": state.step,
                "question_sha256": hashlib.sha256(row["question"].encode()).hexdigest(),
                "response_sha256": [
                    hashlib.sha256(text.encode()).hexdigest() for text in responses
                ],
                "judge": records,
            }
            with audit_path.open("a") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")

        def log_update(step, metrics):
            if rank == 0:
                with (args.output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps({"step": step, **metrics}) + "\n")

        train_updates(
            policy,
            reference,
            optimizer,
            dataset,
            processor,
            state,
            row_count=args.row_count,
            total_updates=updates,
            checkpoint_dir=args.output,
            checkpoint_every=args.checkpoint_every,
            group=group,
            on_update=log_update,
            grade_answer=grade_answer,
            client=client,
            canvas_start_id=config.canvas_start_id,
            canvas_end_id=config.canvas_end_id,
            device=device,
            audit=audit,
            judge_model=args.judge_model,
            fallback_model=args.fallback_model,
        )
        export_policy(args.output / "final", policy, processor)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

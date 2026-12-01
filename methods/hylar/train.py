"""Train the HyLaR supervised cold-start model."""

import argparse
import hashlib
import importlib
import json
import math
import os
import re
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from huggingface_hub import snapshot_download
from transformers import (
    AutoConfig,
    AutoProcessor,
    SiglipImageProcessor,
    SiglipVisionModel,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from methods.hylar.canvas import CanvasCompressor
from methods.hylar.data import CanvasBatch
from methods.hylar.fingerprint import checkpoint_digest
from methods.hylar.model import QwenWithCanvas
from methods.hylar.trainer import CanvasTrainer

BASE_REVISIONS = {
    "3b": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
}
SIGLIP_REVISION = "e8e487298228002f3d8a82e0cd5c8ea9c567f57f"


def load_dataset(factory, source):
    module, separator, function = factory.partition(":")
    if not separator or not module or not function:
        raise ValueError("dataset factory must have the form module:function")
    return getattr(importlib.import_module(module), function)(source)


def dataset_factory_hash(factory):
    module, separator, function = factory.partition(":")
    if not separator or not module or not function:
        raise ValueError("dataset factory must have the form module:function")
    module_file = getattr(importlib.import_module(module), "__file__", None)
    if not module_file or not Path(module_file).is_file():
        raise ValueError("dataset factory must have a readable source file")
    return hashlib.sha256(Path(module_file).read_bytes()).hexdigest()


def model_snapshot(source, revision):
    """Resolve the local snapshot used by from_pretrained."""
    path = Path(source)
    if path.is_dir():
        return path
    return Path(snapshot_download(source, revision=revision, local_files_only=True))


def training_input_digests(source, vision, size, world_size):
    result = [None]
    if world_size == 1 or dist.get_rank() == 0:
        try:
            result[0] = (
                checkpoint_digest(model_snapshot(source, BASE_REVISIONS[size])),
                checkpoint_digest(model_snapshot(vision, SIGLIP_REVISION)),
                None,
            )
        except Exception as exc:  # noqa: BLE001 - inform every distributed rank
            result[0] = (None, None, f"{type(exc).__name__}: {exc}")
    if world_size > 1:
        dist.broadcast_object_list(result, src=0)
    base_digest, vision_digest, error = result[0]
    if error:
        raise ValueError(f"Cannot fingerprint training inputs: {error}")
    return base_digest, vision_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, help="Dataset source passed to the factory"
    )
    parser.add_argument(
        "--dataset-factory", required=True, help="Dataset reader module:function"
    )
    parser.add_argument(
        "--dataset-fingerprint", required=True, help="SHA-256 of the dataset manifest"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", choices=BASE_REVISIONS, default="7b")
    parser.add_argument("--base", help="Local base checkpoint or model ID")
    parser.add_argument("--vision", default="google/siglip2-so400m-patch14-384")
    parser.add_argument("--steps", type=int, default=math.ceil(96193 / 128))
    parser.add_argument("--expected-rows", type=int, default=96193)
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if (
        args.steps < 1
        or args.expected_rows < 1
        or args.global_batch_size < 1
        or args.global_batch_size % world_size
    ):
        parser.error(
            "Steps and batch size must be positive, and the GPU count must divide the global batch"
        )
    if not re.fullmatch(r"[0-9a-f]{64}", args.dataset_fingerprint):
        parser.error("--dataset-fingerprint must be a SHA-256 digest")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        parser.error("Use an empty output directory or --resume")
    dataset = load_dataset(args.dataset_factory, args.data)
    if getattr(dataset, "fingerprint", None) != args.dataset_fingerprint:
        raise ValueError("Dataset manifest fingerprint does not match")
    if len(dataset) != args.expected_rows:
        raise ValueError("Dataset row count does not match the training recipe")
    set_seed(42)
    source = args.base or f"Qwen/Qwen2.5-VL-{args.size.upper()}-Instruct"
    processor = AutoProcessor.from_pretrained(
        source, revision=BASE_REVISIONS[args.size]
    )
    processor.image_processor.size = {
        "shortest_edge": 128 * 28**2,
        "longest_edge": 2000 * 28**2,
    }
    processor.tokenizer.add_tokens(
        ["<|canvas|>", "<|canvas_start|>", "<|canvas_end|>"], special_tokens=False
    )
    model, loading = QwenWithCanvas.from_pretrained(
        source,
        revision=BASE_REVISIONS[args.size],
        dtype=torch.float32,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    problems = {key: value for key, value in loading.items() if value}
    if problems:
        raise ValueError(f"Incomplete base checkpoint: {problems}")
    if len(processor.tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(processor.tokenizer))
    for key, token in (
        ("canvas_id", "<|canvas|>"),
        ("canvas_start_id", "<|canvas_start|>"),
        ("canvas_end_id", "<|canvas_end|>"),
    ):
        setattr(model.config, key, processor.tokenizer.convert_tokens_to_ids(token))
    model.config.canvas_token_num = 8
    model.config.canvas_lambda = 0.5
    model.model.visual.requires_grad_(False)
    vision_config = AutoConfig.from_pretrained(
        args.vision, revision=SIGLIP_REVISION
    ).vision_config
    vision, info = SiglipVisionModel.from_pretrained(
        args.vision,
        config=vision_config,
        revision=SIGLIP_REVISION,
        dtype=torch.float32,
        output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError("Vision checkpoint did not load completely")
    vision.requires_grad_(False)
    model.canvas_vision = vision
    model.canvas_compressor = CanvasCompressor(
        vision_config.hidden_size, model.config.text_config.hidden_size
    )
    image_processor = SiglipImageProcessor.from_pretrained(
        args.vision, revision=SIGLIP_REVISION
    )
    train_args = TrainingArguments(
        output_dir=str(args.output),
        max_steps=args.steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.global_batch_size // world_size,
        learning_rate=1e-5,
        weight_decay=0.01,
        warmup_steps=math.ceil(args.steps * 0.1),
        lr_scheduler_type="cosine",
        bf16=True,
        optim="adamw_torch_fused",
        gradient_checkpointing=world_size == 1,
        remove_unused_columns=False,
        seed=42,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=2,
        logging_steps=1,
        report_to="none",
        dataloader_num_workers=0,
        accelerator_config={"dispatch_batches": False},
        fsdp=world_size > 1,
        fsdp_config={
            "version": 2,
            "activation_checkpointing": True,
            "transformer_layer_cls_to_wrap": ["Qwen2_5_VLDecoderLayer"],
        }
        if world_size > 1
        else None,
    )
    trainer = CanvasTrainer(
        model=model,
        args=train_args,
        train_dataset=dataset,
        processing_class=processor,
        data_collator=CanvasBatch(processor, image_processor),
    )
    base_digest, vision_digest = training_input_digests(
        source, args.vision, args.size, world_size
    )
    recipe = {
        "base": source,
        "base_revision": BASE_REVISIONS[args.size],
        "base_sha256": base_digest,
        "vision": args.vision,
        "vision_revision": SIGLIP_REVISION,
        "vision_sha256": vision_digest,
        "lock_sha256": hashlib.sha256(
            (Path(__file__).resolve().parents[2] / "uv.lock").read_bytes()
        ).hexdigest(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "data": args.data,
        "dataset_factory": args.dataset_factory,
        "dataset_factory_sha256": dataset_factory_hash(args.dataset_factory),
        "dataset_fingerprint": args.dataset_fingerprint,
        "expected_rows": args.expected_rows,
        "world_size": world_size,
        "steps": args.steps,
        "seed": 42,
        "global_batch_size": args.global_batch_size,
        "canvas_tokens": 8,
        "learning_rate": 1e-5,
        "canvas_learning_rate": 1e-4,
        "weight_decay": 0.01,
        "warmup_steps": math.ceil(args.steps * 0.1),
        "max_image_pixels": 2000 * 28**2,
        "code_sha256": {
            name: hashlib.sha256(
                (Path(__file__).parent / name).read_bytes()
            ).hexdigest()
            for name in (
                "train.py",
                "trainer.py",
                "model.py",
                "canvas.py",
                "data.py",
                "fingerprint.py",
            )
        },
    }
    recipe_path = args.output / "hylar_sft_recipe.json"
    checkpoint = None
    if args.resume:
        checkpoint = get_last_checkpoint(str(args.output))
        if checkpoint is None or json.loads(recipe_path.read_text()) != recipe:
            raise ValueError("Resume requires a checkpoint and the same recipe")
    if trainer.is_world_process_zero():
        args.output.mkdir(parents=True, exist_ok=True)
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model()
    trainer.save_state()


if __name__ == "__main__":
    main()

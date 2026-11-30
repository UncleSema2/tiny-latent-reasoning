"""Evaluate LVR checkpoints using the pinned author's evaluator functions."""

import argparse
import ast
import csv
import json
import os
from base64 import b64decode, b64encode
from functools import lru_cache
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from qwen_vl_utils import process_vision_info
from src.model.qwen_lvr_model import QwenWithLVR
from src.train.monkey_patch_forward_lvr import (
    replace_qwen2_5_with_mixed_modality_forward_lvr,
)
from transformers import AutoConfig, AutoProcessor

UPSTREAM = Path("evaluation/evaluation.py")
REVISIONS = {
    "vstar": ("craigwu/vstar_bench", "d9ae62c903da0c98336e85c5ee89cd863b04b4da"),
    "mmvp": ("MMVP/MMVP", "37eafecab8a3940c50c2ade5b36de69dbc99a8cf"),
    "blink": ("BLINK-Benchmark/BLINK", "a3666eb249237ba3d5eca8db21176cc47967e040"),
}


@lru_cache(maxsize=512)
def public_file(benchmark, path):
    dataset, revision = REVISIONS[benchmark]
    return Path(hf_hub_download(dataset, path, repo_type="dataset", revision=revision))


def read_public(benchmark, path):
    return public_file(benchmark, path).read_bytes()


def open_image(data):
    with Image.open(BytesIO(data)) as image:
        return ImageOps.exif_transpose(image).copy()


def rng_state():
    return {
        "cpu": b64encode(torch.get_rng_state().numpy().tobytes()).decode("ascii"),
        "cuda": b64encode(torch.cuda.get_rng_state().numpy().tobytes()).decode("ascii"),
    }


def restore_rng(state):
    cpu = torch.frombuffer(bytearray(b64decode(state["cpu"])), dtype=torch.uint8)
    cuda = torch.frombuffer(bytearray(b64decode(state["cuda"])), dtype=torch.uint8)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)


def blink_rows(tasks):
    for task in tasks:
        parquet = public_file("blink", f"{task}/val-00000-of-00001.parquet")
        for row in pq.read_table(parquet).to_pylist():
            options = "".join(
                f"{chr(65 + i)}. {choice}\n" for i, choice in enumerate(row["choices"])
            )
            label = row["answer"][1 if len(row["answer"]) > 1 else 0].upper()
            images = [
                row[f"image_{i}"]["bytes"] for i in range(1, 5) if row.get(f"image_{i}")
            ]
            yield (
                row["idx"],
                task,
                row["question"] + "\nOptions:\n" + options,
                label,
                lambda images=images: [open_image(image) for image in images],
            )


def examples(benchmark, tasks):
    if benchmark == "blink":
        yield from blink_rows(tasks)
    elif benchmark == "vstar":
        questions = read_public(benchmark, "test_questions.jsonl")
        for line in questions.splitlines():
            row = json.loads(line)
            yield (
                row["question_id"],
                row["category"],
                row["text"],
                row["label"],
                lambda path=row["image"]: open_image(read_public(benchmark, path)),
            )
    else:
        questions = read_public(benchmark, "Questions.csv")
        if (
            sha256(questions).hexdigest()
            != "f10b751410b678f8c922124c2b6dd0d6370d78d3dffc9e83458d109b0746e12f"
        ):
            raise ValueError("Unexpected MMVP labels")
        for row in csv.DictReader(StringIO(questions.decode())):
            index = row["Index"]
            label = row["Correct Answer"]
            if label in {"(a)", "(b)"}:
                label = label[1].upper()
            question = row["Question"] + "\nOptions:\n" + row["Options"]
            yield (
                index,
                "mmvp",
                question.replace("(a)", "A.").replace("(b)", "B."),
                label,
                lambda index=index: open_image(
                    read_public(benchmark, f"MMVP Images/{index}.jpg")
                ),
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument(
        "--benchmarks", nargs="+", choices=REVISIONS, default=list(REVISIONS)
    )
    parser.add_argument(
        "--blink-tasks",
        nargs="+",
        default=[
            "Counting",
            "IQ_Test",
            "Jigsaw",
            "Relative_Reflectance",
            "Spatial_Relation",
        ],
    )
    parser.add_argument("--save-rng", action="store_true")
    args = parser.parse_args()
    save_rng = vars(args).pop("save_rng")
    torch.manual_seed(42)

    # Import only the public inference and scoring functions. The author script's
    # module-level checkpoint client is unrelated to inference from local weights.
    functions = {
        "accuracy_reward",
        "get_task_instruction",
        "create_messages",
        "load_model_and_processor",
        "run_inference",
    }
    source = UPSTREAM.read_text()
    tree = ast.parse(source)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in functions
    ]
    namespace = {
        "torch": torch,
        "AutoConfig": AutoConfig,
        "AutoProcessor": AutoProcessor,
        "QwenWithLVR": QwenWithLVR,
        "process_vision_info": process_vision_info,
        "replace_qwen2_5_with_mixed_modality_forward_lvr": replace_qwen2_5_with_mixed_modality_forward_lvr,
    }
    exec(compile(tree, str(UPSTREAM), "exec"), namespace)  # noqa: S102
    model, processor, _ = namespace["load_model_and_processor"](args.checkpoint)
    if save_rng:
        torch.manual_seed(42)
    infer = namespace["run_inference"]
    score = namespace["accuracy_reward"]
    instruction = namespace["get_task_instruction"]
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "output": str(args.output),
        "datasets": REVISIONS,
        "upstream_evaluator_sha256": sha256(source.encode()).hexdigest(),
        "generation_settings": model.generation_config.to_dict(),
        "image_processor": processor.image_processor.to_dict(),
    }
    if save_rng:
        config["seed"] = 42
        config["rng_in_predictions"] = True
    manifest = args.output / "manifest.json"
    rendered = json.dumps(config, indent=2, sort_keys=True) + "\n"
    if manifest.exists() and manifest.read_text() != rendered:
        raise ValueError("The output directory contains a different evaluation")
    manifest.write_text(rendered)
    print(f"Loaded {args.checkpoint}", flush=True)

    for benchmark in args.benchmarks:
        for steps in args.steps:
            path = args.output / f"{benchmark}-{steps}.jsonl"
            previous = (
                [json.loads(line) for line in path.read_text().splitlines()]
                if path.exists()
                else []
            )
            known = {row["id"] for row in previous}
            if len(known) != len(previous):
                raise ValueError(f"Duplicate predictions in {path}")
            if save_rng and previous:
                restore_rng(previous[-1]["rng_after"])
            category_counts = {}
            with path.open("a", buffering=1) as output:
                results = list(previous)
                for index, category, text, label, load_images in examples(
                    benchmark, args.blink_tasks
                ):
                    if index in known:
                        continue
                    images = load_images()
                    answer = infer(
                        model,
                        processor,
                        images,
                        text + instruction(benchmark),
                        steps,
                        "steps",
                    )[0]
                    row = {
                        "id": index,
                        "category": category,
                        "label": label,
                        "prediction": answer,
                        "correct": score(answer, label),
                    }
                    if save_rng:
                        row["rng_after"] = rng_state()
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    results.append(row)
                    if len(results) % 50 == 0:
                        print(f"{benchmark} {steps}: {len(results)}", flush=True)
            for row in results:
                for category in {"overall", row["category"]}:
                    counts = category_counts.setdefault(
                        category, {"correct": 0, "total": 0}
                    )
                    counts["total"] += 1
                    counts["correct"] += row["correct"]
            summary = path.with_suffix(".summary.json")
            temporary = summary.with_suffix(".tmp")
            temporary.write_text(json.dumps(category_counts, indent=2) + "\n")
            os.replace(temporary, summary)
            print(f"{benchmark} {steps}: {category_counts}", flush=True)


if __name__ == "__main__":
    main()

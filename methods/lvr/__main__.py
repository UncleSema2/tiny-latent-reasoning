"""Reproduce the 7B SFT and 3B SFT/GRPO comparisons from pinned public inputs."""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from .training.data import ANNOTATIONS, prepare_annotations

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=1, help="GPUs for SFT on one node")
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--independent-reference", action="store_true")
    parser.add_argument(
        "--with-ablations",
        action="store_true",
        help="Also train and evaluate the three Table 3 variants",
    )
    args = parser.parse_args()
    if args.gpus < 1 or 64 % args.gpus:
        parser.error("--gpus must divide the global SFT batch of 64 packs")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    data = args.data.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error("--output must be a new directory")
    annotations = (
        prepare_annotations(data, [*ANNOTATIONS, "virl39k.json"]) / "virl39k.json"
    )
    images = data / "images"
    if not (images / "ViRL39K").is_dir():
        images = Path(
            hf_hub_download(
                "TIGER-Lab/ViRL39K",
                "images.zip",
                repo_type="dataset",
                revision="812ec617dea4bc8a4e751663b88e4ebb7de4d00e",
            )
        )
    output.mkdir(parents=True, exist_ok=False)

    def run(*arguments):
        subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)

    def train_sft(size, variant=None):
        run(
            "scripts/lvr_sft.py",
            "--size",
            size,
            "--data",
            data,
            "--output",
            output / (f"{size}-{variant}" if variant else size),
            "--gpus",
            args.gpus,
            "--accumulation",
            64 // args.gpus,
            "--eval-batch-size",
            args.eval_batch_size,
            *(["--variant", variant] if variant else []),
        )

    for size in ("7b", "3b"):
        train_sft(size)

    grpo = output / "3b-grpo"
    run(
        "-m",
        "methods.lvr.grpo_calibration",
        "--recipe",
        "released",
        "--checkpoint",
        output / "3b/model",
        "--annotations",
        annotations,
        "--images",
        images,
        "--steps",
        1500,
        "--output",
        grpo,
        *(["--independent-reference"] if args.independent_reference else []),
    )
    for steps in (4, 8, 16):
        run(
            "scripts/baseline.py",
            "lvr",
            "--size",
            "3b",
            "--checkpoint",
            grpo / "checkpoint-1500",
            "--lvr-steps",
            steps,
            "--batch-size",
            args.eval_batch_size,
            "--output",
            grpo / f"evaluation-{steps}",
        )

    if args.with_ablations:
        for variant in ("simple", "glu", "latent-end"):
            train_sft("7b", variant)


if __name__ == "__main__":
    main()

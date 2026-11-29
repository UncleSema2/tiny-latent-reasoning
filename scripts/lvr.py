"""Reproduce the 7B SFT and 3B SFT/GRPO comparisons from prepared LVR data."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, default=1, help="GPUs for SFT on one node")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--independent-reference", action="store_true")
    args = parser.parse_args()
    if args.gpus < 1 or 64 % args.gpus:
        parser.error("--gpus must divide the global SFT batch of 64 packs")
    if args.eval_batch_size < 1:
        parser.error("--eval-batch-size must be positive")
    data = args.data.resolve()
    annotations = data / "lvr_data/virl39k.json"
    images = data / "images"
    if not annotations.is_file() or not (images / "ViRL39K").is_dir():
        parser.error("provide lvr_data/virl39k.json and images/ViRL39K under --data")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    def run(*arguments):
        subprocess.run([sys.executable, *map(str, arguments)], cwd=ROOT, check=True)

    for size in ("7b", "3b"):
        run(
            "scripts/lvr_sft.py",
            "--size",
            size,
            "--data",
            data,
            "--output",
            output / size,
            "--gpus",
            args.gpus,
            "--accumulation",
            64 // args.gpus,
            "--eval-batch-size",
            args.eval_batch_size,
        )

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


if __name__ == "__main__":
    main()

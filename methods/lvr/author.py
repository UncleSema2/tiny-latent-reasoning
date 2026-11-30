"""Reproduce LVR using the pinned authors' trainers and the project evaluation suite."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from filelock import FileLock
from huggingface_hub import hf_hub_download, snapshot_download

from .training.data import ANNOTATIONS, load_rows, prepare_annotations, prepare_images

ROOT = Path(__file__).resolve().parents[2]
TRAINER = Path(__file__).with_name("author_train.py")
AUTHOR_EVALUATOR = Path(__file__).with_name("author_eval.py")
UPSTREAM_REVISION = "637a9f7e17e865b1372b65f182197fbc4a5a1449"
BASE_REVISIONS = {
    "3b": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
}
TRAINING_METADATA = "meta_data_lvr_sft_stage1.json"
VIRL_ANNOTATIONS = "virl39k.json"
ANNOTATION_DIGESTS = {
    TRAINING_METADATA: "9f0c244107cce6e235e9a052e417a2b9b414ef86da08f2797dd67eb4521a8689",
    VIRL_ANNOTATIONS: "4527db825fb5725e01e849e6386f8d943315b6ec2f157cbb086911e15a2d7f8f",
}
CAPTURE_RECIPE = r"""
set -eo pipefail
deepspeed() { printf '%s\0' "$WANDB_PROJECT" "$@"; }
source "$1"
"""


def checked_annotations(directory, name):
    content = (directory / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != ANNOTATION_DIGESTS[name]:
        raise ValueError(f"Unexpected revision of {name}")
    return json.loads(content)


def prepare_virl_images(data, rows):
    destination = data / "images"
    names = {row["image"] for row in rows}
    with FileLock(data / ".lvr-data.lock"):
        if all((destination / name).is_file() for name in names):
            return
        if (destination / "ViRL39K").exists():
            raise ValueError("The ViRL39K image directory is incomplete")
        archive = hf_hub_download(
            "TIGER-Lab/ViRL39K",
            "images.zip",
            repo_type="dataset",
            revision="812ec617dea4bc8a4e751663b88e4ebb7de4d00e",
        )
        with TemporaryDirectory(dir=destination) as staging, ZipFile(archive) as images:
            staging = Path(staging)
            for name in sorted(names):
                relative = Path(name).relative_to("ViRL39K")
                if ".." in relative.parts:
                    raise ValueError(f"Unexpected ViRL39K image path: {name}")
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with images.open(name) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            (staging / "ViRL39K").rename(destination / "ViRL39K")


def prepare_data(data, output):
    directory = prepare_annotations(
        data, [*ANNOTATIONS, TRAINING_METADATA, VIRL_ANNOTATIONS]
    )
    metadata = checked_annotations(directory, TRAINING_METADATA)
    virl = checked_annotations(directory, VIRL_ANNOTATIONS)
    prepare_images(data, load_rows(data))
    prepare_virl_images(data, virl)
    for source in metadata:
        source["data_path"] = str(directory / Path(source["data_path"]).name)
        source["image_folder"] = str(data / "images")
    stage1 = output / TRAINING_METADATA
    stage1.write_text(json.dumps(metadata, indent=2) + "\n")
    return stage1, directory / VIRL_ANNOTATIONS


def author_arguments(upstream, stage, size):
    script = f"scripts/finetune_lvr_stage{stage}_{size}.sh"
    capture = subprocess.check_output(
        ["bash", "-c", CAPTURE_RECIPE, "--", script], cwd=upstream
    )
    project, entrypoint, *arguments = capture.decode().split("\0")[:-1]
    expected = "src/train/train_lvr.py" if stage == 1 else "src/train/train_grpo.py"
    if entrypoint != expected:
        raise ValueError(f"Unexpected training entry point in {script}")
    # The released GRPO script ends with a literal line-continuation character.
    if stage == 2 and arguments[-1:] == ["\\"]:
        arguments.pop()
    if "--online_checkpoint" in arguments:
        # The released 3B SFT script expands an unset variable here.
        position = arguments.index("--online_checkpoint") + 1
        if arguments[position].startswith("--"):
            arguments.insert(position, "False")
    if len(arguments) % 2 or any(not flag.startswith("--") for flag in arguments[::2]):
        raise ValueError(f"Unexpected training arguments in {script}")
    options = dict(zip(arguments[::2], arguments[1::2], strict=True))
    options["--online_checkpoint"] = "False"
    return project, options


def training_environment(upstream, stage, project=None):
    environment = {
        **os.environ,
        "LVR_AUTHOR_STAGE": stage,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(
            map(str, (upstream, upstream / "src", upstream / "src/train"))
        ),
    }
    if project:
        environment.update(WANDB_MODE="offline", WANDB_PROJECT=project)
    return environment


def train(upstream, python, stage, size, overrides):
    project, arguments = author_arguments(upstream, stage, size)
    kind = "sft" if stage == 1 else "grpo"
    if stage == 2:
        arguments.pop("--num_train_epochs")
        arguments.update(
            {
                "--run_name": "LVR-3B-stage2-paper",
                "--max_steps": "1500",
                "--learning_rate": "1e-5",
                "--beta": "0.04",
            }
        )
    arguments.update(overrides)
    command = [
        python,
        "-m",
        "deepspeed.launcher.runner",
        "--num_gpus",
        "8",
        TRAINER,
        *(str(item) for pair in arguments.items() for item in pair),
    ]
    environment = training_environment(upstream, kind, project)
    environment["WANDB_DIR"] = str(Path(arguments["--output_dir"]).parent)
    subprocess.run(command, cwd=upstream, env=environment, check=True)


def evaluate_author(upstream, python, size, checkpoint, output):
    tasks = ["IQ_Test", "Jigsaw"]
    if size == "7b":
        tasks.extend(("Counting", "Relative_Reflectance", "Spatial_Relation"))
    subprocess.run(
        [
            python,
            AUTHOR_EVALUATOR,
            "--checkpoint",
            checkpoint,
            "--output",
            output,
            "--benchmarks",
            "mmvp",
            "vstar",
            "blink",
            "--steps",
            "4",
            "8",
            "16",
            "--blink-tasks",
            *tasks,
            "--save-rng",
        ],
        cwd=upstream,
        env=training_environment(upstream, "evaluation"),
        check=True,
    )


def evaluate(size, model, output, batch_size):
    for steps in (4, 8, 16):
        subprocess.run(
            [
                sys.executable,
                "scripts/baseline.py",
                "lvr",
                "--size",
                size,
                "--checkpoint",
                model,
                "--lvr-steps",
                str(steps),
                "--batch-size",
                str(batch_size),
                "--output",
                output / str(steps),
            ],
            cwd=ROOT,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--sft-python", type=Path, required=True)
    parser.add_argument("--grpo-python", type=Path, required=True)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    args = parser.parse_args()
    upstream, data, output = (
        p.resolve() for p in (args.upstream, args.data, args.output)
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
    ).strip()
    changed = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=upstream,
        text=True,
    )
    if revision != UPSTREAM_REVISION or changed:
        parser.error(
            f"--upstream must be a checkout with no tracked changes at {UPSTREAM_REVISION}"
        )
    if output.exists() or args.eval_batch_size < 1:
        parser.error("Use a new --output directory and a positive --eval-batch-size")
    sft_python, grpo_python = (
        p.absolute() for p in (args.sft_python, args.grpo_python)
    )
    if not all(os.access(p, os.X_OK) for p in (sft_python, grpo_python)):
        parser.error("Provide the Python executable from each training environment")

    for executable, expected in ((sft_python, "4.54.1"), (grpo_python, "4.51.3")):
        version = subprocess.check_output(
            [executable, "-c", "import transformers; print(transformers.__version__)"],
            text=True,
        ).strip()
        if version != expected:
            parser.error(
                f"{executable} must use Transformers {expected}, found {version}"
            )

    output.mkdir(parents=True)
    metadata, virl = prepare_data(data, output)
    bases = {}
    for size, revision in BASE_REVISIONS.items():
        bases[size] = snapshot_download(
            f"Qwen/Qwen2.5-VL-{size.upper()}-Instruct",
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
        )
        checkpoint = output / f"{size}-sft"
        train(
            upstream,
            sft_python,
            1,
            size,
            {
                "--model_id": bases[size],
                "--data_path": metadata,
                "--output_dir": checkpoint,
            },
        )

    reference = output / "3b-grpo-reference"
    subprocess.run(
        [grpo_python, TRAINER, output / "3b-sft", reference],
        cwd=upstream,
        env=training_environment(upstream, "prepare-reference"),
        check=True,
    )
    policy = output / "3b-grpo"
    train(
        upstream,
        grpo_python,
        2,
        "3b",
        {
            "--deepspeed": "scripts/zero2.json",
            "--model_id": bases["3b"],
            "--checkpoint_name": reference,
            "--data_path": virl,
            "--image_folder": data / "images",
            "--output_dir": policy,
        },
    )
    for size, stage, final_step in (
        ("3b", "3b-sft", 2500),
        ("7b", "7b-sft", 2500),
        ("3b", "3b-grpo", 1500),
    ):
        state = json.loads((output / stage / "trainer_state.json").read_text())
        if state["global_step"] != final_step:
            raise ValueError(
                f"Expected the final optimizer step {final_step} for {stage}"
            )
        evaluate_author(
            upstream,
            sft_python,
            size,
            output / stage,
            output / "author-evaluation" / stage,
        )
        evaluate(
            size, output / stage, output / "evaluation" / stage, args.eval_batch_size
        )


if __name__ == "__main__":
    main()

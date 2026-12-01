"""Run HyLaR SFT, RL, and main evaluations from one pinned configuration."""

import argparse
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from methods.hylar.fingerprint import checkpoint_digest

ROOT = Path(__file__).resolve().parents[2]


def _arguments(config, output):
    size = config["size"]
    gpus = config["gpus"]
    if (
        size not in {"3b", "7b"}
        or not isinstance(gpus, int)
        or gpus < 1
        or gpus > 16
        or 64 % gpus
    ):
        raise ValueError(
            "size must be 3b or 7b and gpus must divide 64 and not exceed 16"
        )
    sft, rl = config["sft"], config["rl"]
    launch = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={gpus}",
        "--module",
    ]
    sft_command = launch + [
        "methods.hylar.train",
        "--size",
        size,
        "--data",
        sft["data"],
        "--dataset-factory",
        sft["dataset_factory"],
        "--dataset-fingerprint",
        sft["dataset_fingerprint"],
        "--output",
        str(output / "sft"),
    ]
    for key in ("base", "vision"):
        if key in sft:
            sft_command.extend([f"--{key}", sft[key]])
    rl_command = launch + [
        "methods.hylar.train_rl",
        "--model-checkpoint",
        str(output / "sft"),
        "--data",
        rl["data"],
        "--dataset-factory",
        rl["dataset_factory"],
        "--dataset-fingerprint",
        rl["dataset_fingerprint"],
        "--row-count",
        str(rl["row_count"]),
        "--output",
        str(output / "rl"),
        "--judge-model",
        rl.get("judge_model", "gpt-5"),
        "--fallback-model",
        rl.get("fallback_model", ""),
    ]
    if rl.get("judge_client_factory"):
        rl_command.extend(["--judge-client-factory", rl["judge_client_factory"]])
    evaluation = config["evaluation"]
    if not isinstance(evaluation.get("deterministic", True), bool):
        raise TypeError("Evaluation deterministic must be a boolean")
    steps = evaluation.get("latent_steps", {})
    if not isinstance(steps, dict) or set(steps) - {"sft", "rl"}:
        raise ValueError("Evaluation latent_steps must contain only sft and rl")
    if any(type(value) is not int or value < 1 for value in steps.values()):
        raise ValueError("Evaluation latent steps must be positive integers")
    batches = evaluation["batch_sizes"]
    if any(not isinstance(value, int) or value < 1 for value in batches.values()):
        raise ValueError("Evaluation batch sizes must be positive integers")
    suites = tomllib.loads((ROOT / "recipes/benchmarks.toml").read_text())["hylar"][
        f"tasks_{size}"
    ]
    if set(batches) != set(suites):
        raise ValueError(
            "Provide a measured batch size for every benchmark in the selected suite"
        )
    return sft_command, rl_command, batches


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_fingerprint():
    paths = list((ROOT / "methods/hylar").glob("*.py"))
    for task in (
        "vstar",
        "hrbench",
        "mmstar",
        "mmvp",
        "seedbench_2_plus",
        "blink",
        "hallusion",
    ):
        paths.extend(
            path
            for path in (ROOT / "tasks" / task).glob("*")
            if path.suffix in {".py", ".yaml"}
        )
    paths.extend(
        ROOT / path
        for path in (
            "scripts/baseline.py",
            "recipes/benchmarks.toml",
            "recipes/datasets.toml",
            "uv.lock",
        )
    )
    data = {str(path.relative_to(ROOT)): _digest(path) for path in sorted(paths)}
    git = ["git", "-C", str(ROOT / "vendor/lmms-eval")]
    if subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip():
        raise ValueError("The lmms-eval submodule has uncommitted changes")
    data["lmms-eval"] = subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True
    ).strip()
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _marker(path, contents):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(contents, sort_keys=True, indent=2) + "\n")
    temporary.replace(path)


def _completed_model(marker, checkpoint):
    if not marker.exists():
        return False
    stored = json.loads(marker.read_text())
    if stored["sha256"] != checkpoint_digest(checkpoint):
        raise ValueError(f"Completed checkpoint has changed: {checkpoint}")
    return True


def _check_evaluation_provenance(registry, source):
    current = json.loads(source.read_text())
    identity = {
        key: current[key] for key in ("factory", "factory_sha256", "loader_fingerprint")
    }
    if registry.exists():
        stored = json.loads(registry.read_text())
        if stored["loader"] != identity:
            raise ValueError("Evaluation dataset loader changed between tasks")
    else:
        stored = {"loader": identity, "datasets": {}}
    for name, fingerprint in current["datasets"].items():
        previous = stored["datasets"].setdefault(name, fingerprint)
        if previous != fingerprint:
            raise ValueError(f"Evaluation dataset manifest changed: {name}")
    _marker(registry, stored)


def run(config, output, config_sha256):
    sft_command, rl_command, batches = _arguments(config, output)
    source_sha256 = _source_fingerprint()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = output / "reproduction.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != {
                "config_sha256": config_sha256,
                "source_sha256": source_sha256,
            }:
                raise ValueError(
                    "Output belongs to a different configuration or source revision"
                )
        else:
            _marker(
                manifest,
                {"config_sha256": config_sha256, "source_sha256": source_sha256},
            )

        sft, sft_done = output / "sft", output / "sft.done.json"
        if not _completed_model(sft_done, sft):
            if sft.exists() and any(sft.iterdir()):
                sft_command.append("--resume")
            subprocess.run(sft_command, cwd=ROOT, check=True)
            _marker(sft_done, {"sha256": checkpoint_digest(sft)})

        rl, rl_done = output / "rl", output / "rl.done.json"
        if not _completed_model(rl_done, rl / "final"):
            if (rl / "final").exists():
                raise ValueError(
                    "An unrecorded final RL export requires manual verification"
                )
            if rl.exists() and any(rl.iterdir()):
                candidates = [
                    p
                    for p in rl.glob("checkpoint-*")
                    if re.fullmatch(r"checkpoint-\d+", p.name)
                    and (p / "training.json").is_file()
                ]
                if not candidates:
                    raise ValueError(
                        "RL output exists without a complete resumable checkpoint"
                    )
                latest = max(candidates, key=lambda p: int(p.name.split("-")[-1]))
                rl_command.extend(["--resume", str(latest)])
            subprocess.run(rl_command, cwd=ROOT, check=True)
            _marker(rl_done, {"sha256": checkpoint_digest(rl / "final")})

        for stage, checkpoint in (("sft", sft), ("rl", rl / "final")):
            for task, batch in batches.items():
                destination = output / "evaluation" / stage / task
                done = output / "evaluation" / stage / f"{task}.done.json"
                if done.exists():
                    record = json.loads(done.read_text())
                    if any(
                        not (destination / name).is_file()
                        or _digest(destination / name) != digest
                        for name, digest in record["files"].items()
                    ):
                        raise ValueError(
                            f"Completed evaluation has changed: {destination}"
                        )
                    if config["evaluation"].get("dataset_loader_factory"):
                        _check_evaluation_provenance(
                            output / "evaluation" / "dataset_manifests.json",
                            destination / "dataset_loader_provenance.json",
                        )
                    continue
                command = [
                    sys.executable,
                    str(ROOT / "scripts/baseline.py"),
                    "hylar",
                    "--size",
                    config["size"],
                    "--checkpoint",
                    str(checkpoint),
                    "--hylar-steps",
                    str(config["evaluation"].get("latent_steps", {}).get(stage, 32)),
                    "--hylar-reasoning",
                    "--task",
                    task,
                    "--batch-size",
                    str(batch),
                    "--output",
                    str(destination),
                ]
                if config["evaluation"].get("deterministic", True):
                    command.append("--hylar-deterministic")
                if config["evaluation"].get("dataset_loader_factory"):
                    command.extend(
                        [
                            "--dataset-loader-factory",
                            config["evaluation"]["dataset_loader_factory"],
                        ]
                    )
                subprocess.run(command, cwd=ROOT, check=True)
                results = sorted(destination.rglob("*_results.json"))
                samples = sorted(destination.rglob("*_samples_*.jsonl"))
                if not results or not samples:
                    raise ValueError(
                        f"Evaluation lacks results or sample logs: {destination}"
                    )
                files = results + samples
                if config["evaluation"].get("dataset_loader_factory"):
                    provenance = destination / "dataset_loader_provenance.json"
                    if not provenance.is_file():
                        raise ValueError("Evaluation lacks dataset loader provenance")
                    _check_evaluation_provenance(
                        output / "evaluation" / "dataset_manifests.json", provenance
                    )
                    files.append(provenance)
                _marker(
                    done,
                    {
                        "files": {
                            str(path.relative_to(destination)): _digest(path)
                            for path in files
                        }
                    },
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    config = tomllib.loads(raw.decode())
    output = args.output.resolve()
    digest = hashlib.sha256(raw).hexdigest()
    if "models" not in config:
        run(config, output, digest)
        return
    models = config["models"]
    if (
        set(config) != {"models"}
        or not isinstance(models, dict)
        or set(models)
        != {
            "3b",
            "7b",
        }
    ):
        raise ValueError("The complete run requires exactly models.3b and models.7b")
    for size in ("3b", "7b"):
        if not isinstance(models[size], dict) or models[size].get("size") != size:
            raise ValueError(f"models.{size}.size must be {size}")
        _arguments(models[size], output / size)
    for size in ("3b", "7b"):
        run(models[size], output / size, digest)


if __name__ == "__main__":
    main()

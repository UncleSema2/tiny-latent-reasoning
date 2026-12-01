import json
import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from methods.hylar import reproduce


class ReproductionTests(unittest.TestCase):
    def test_complete_run_parses_real_toml_and_both_suites(self):
        suites = tomllib.loads((reproduce.ROOT / "recipes/benchmarks.toml").read_text())
        sections = []
        for size in ("3b", "7b"):
            sections.extend(
                [
                    f'[models.{size}]\nsize = "{size}"\ngpus = 8',
                    f'[models.{size}.sft]\ndata = "sft"\ndataset_factory = "r:s"\ndataset_fingerprint = "a"',
                    f'[models.{size}.rl]\ndata = "rl"\ndataset_factory = "r:r"\ndataset_fingerprint = "b"\nrow_count = 1',
                    f"[models.{size}.evaluation.batch_sizes]\n"
                    + "\n".join(
                        f"{task} = 16" for task in suites["hylar"][f"tasks_{size}"]
                    ),
                ]
            )
        with TemporaryDirectory() as output:
            root = Path(output)
            source = root / "run.toml"
            source.write_text("\n".join(sections))
            with (
                patch.object(
                    sys,
                    "argv",
                    ["reproduce", "--config", str(source), "--output", str(root)],
                ),
                patch.object(reproduce, "run") as run,
            ):
                reproduce.main()
            self.assertEqual(
                [call.args[0]["size"] for call in run.call_args_list], ["3b", "7b"]
            )

    def test_complete_run_validates_both_models_before_running(self):
        small = self.config()
        large = self.config()
        large["size"] = "7b"
        suites = tomllib.loads((reproduce.ROOT / "recipes/benchmarks.toml").read_text())
        large["evaluation"]["batch_sizes"] = {
            task: 16 for task in suites["hylar"]["tasks_7b"]
        }
        config = {"models": {"3b": small, "7b": large}}
        with TemporaryDirectory() as output:
            root = Path(output)
            source = root / "run.toml"
            source.write_text("# parsed separately")
            argv = ["reproduce", "--config", str(source), "--output", str(root)]
            with (
                patch.object(sys, "argv", argv),
                patch.object(reproduce.tomllib, "loads", return_value=config),
                patch.object(reproduce, "_arguments") as validate,
                patch.object(reproduce, "run") as run,
            ):
                reproduce.main()
            self.assertEqual(validate.call_count, 2)
            self.assertEqual(
                [call.args[1] for call in run.call_args_list],
                [root / "3b", root / "7b"],
            )

            with (
                patch.object(sys, "argv", argv),
                patch.object(reproduce.tomllib, "loads", return_value=config),
                patch.object(
                    reproduce, "_arguments", side_effect=[None, ValueError("bad 7b")]
                ),
                patch.object(reproduce, "run") as run,
                self.assertRaisesRegex(ValueError, "bad 7b"),
            ):
                reproduce.main()
            run.assert_not_called()

    def test_evaluations_must_use_the_same_dataset_manifests(self):
        with TemporaryDirectory() as output:
            root = Path(output)
            source, registry = root / "source.json", root / "registry.json"
            provenance = {
                "factory": "reader:build",
                "factory_sha256": "a",
                "loader_fingerprint": "b",
                "datasets": {"repo@revision": "first"},
            }
            source.write_text(json.dumps(provenance))
            reproduce._check_evaluation_provenance(registry, source)
            reproduce._check_evaluation_provenance(registry, source)
            provenance["datasets"]["repo@revision"] = "second"
            source.write_text(json.dumps(provenance))
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                reproduce._check_evaluation_provenance(registry, source)

    def config(self):
        suites = tomllib.loads((reproduce.ROOT / "recipes/benchmarks.toml").read_text())
        return {
            "size": "3b",
            "gpus": 8,
            "sft": {
                "data": "sft-data",
                "dataset_factory": "reader:sft",
                "dataset_fingerprint": "a" * 64,
            },
            "rl": {
                "data": "rl-data",
                "dataset_factory": "reader:rl",
                "dataset_fingerprint": "b" * 64,
                "row_count": 100,
                "judge_model": "replacement",
                "judge_client_factory": "judge:build",
            },
            "evaluation": {
                "batch_sizes": {task: 16 for task in suites["hylar"]["tasks_3b"]}
            },
        }

    def test_runs_stages_once_and_checks_configuration_on_resume(self):
        calls = []
        config = self.config()
        config["evaluation"]["dataset_loader_factory"] = "reader:build"
        config["evaluation"]["latent_steps"] = {"sft": 16, "rl": 32}

        def execute(command, *, cwd, check):
            calls.append(command)
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            if "scripts/baseline.py" in command[1]:
                (destination / "run_results.json").write_text(json.dumps({"ok": True}))
                (destination / "run_samples_task.jsonl").write_text("{}\n")
                (destination / "dataset_loader_provenance.json").write_text(
                    json.dumps(
                        {
                            "factory": "reader:build",
                            "factory_sha256": "a",
                            "loader_fingerprint": "b",
                            "datasets": {"repo@revision": "c"},
                        }
                    )
                )

        def checkpoint(path):
            return "digest:" + str(path)

        with TemporaryDirectory() as output:
            root = Path(output)
            with (
                patch.object(reproduce, "_source_fingerprint", return_value="source"),
                patch.object(reproduce, "checkpoint_digest", side_effect=checkpoint),
                patch.object(reproduce.subprocess, "run", side_effect=execute),
            ):
                reproduce.run(config, root, "config")
                count = len(calls)
                self.assertEqual(
                    count, 2 + 2 * len(self.config()["evaluation"]["batch_sizes"])
                )
                self.assertIn("--judge-client-factory", calls[1])
                self.assertTrue(
                    all("--hylar-deterministic" in call for call in calls[2:])
                )
                for call in calls[2:]:
                    stage = Path(call[call.index("--output") + 1]).parent.name
                    self.assertEqual(
                        call[call.index("--hylar-steps") + 1],
                        {"sft": "16", "rl": "32"}[stage],
                    )
                reproduce.run(config, root, "config")
                self.assertEqual(len(calls), count)
                with self.assertRaisesRegex(ValueError, "different configuration"):
                    reproduce.run(config, root, "different")
                result = next((root / "evaluation").rglob("*_results.json"))
                result.write_text("changed")
                with self.assertRaisesRegex(ValueError, "evaluation has changed"):
                    reproduce.run(config, root, "config")

    def test_requires_an_explicit_batch_size_for_each_suite(self):
        config = self.config()
        config["evaluation"]["batch_sizes"].pop("mmstar")
        with self.assertRaisesRegex(ValueError, "every benchmark"):
            reproduce._arguments(config, Path("output"))

    def test_rejects_invalid_stage_latent_steps(self):
        for value in ({"sft": 0}, {"rl": True}, {"unknown": 16}, []):
            config = self.config()
            config["evaluation"]["latent_steps"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                reproduce._arguments(config, Path("output"))

    def test_interrupted_rl_uses_latest_complete_checkpoint(self):
        calls = []

        def execute(command, *, cwd, check):
            calls.append(command)
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir(parents=True, exist_ok=True)
            if "scripts/baseline.py" in command[1]:
                (destination / "run_results.json").write_text("{}")
                (destination / "run_samples_task.jsonl").write_text("{}\n")

        with TemporaryDirectory() as output:
            root = Path(output)
            (root / "sft").mkdir()
            reproduce._marker(root / "sft.done.json", {"sha256": "digest"})
            for name in ("checkpoint-2", "checkpoint-10", "checkpoint-11.partial"):
                directory = root / "rl" / name
                directory.mkdir(parents=True)
                (directory / "training.json").write_text("{}")
            with (
                patch.object(reproduce, "_source_fingerprint", return_value="source"),
                patch.object(reproduce, "checkpoint_digest", return_value="digest"),
                patch.object(reproduce.subprocess, "run", side_effect=execute),
            ):
                reproduce.run(self.config(), root, "config")
            self.assertIn("--resume", calls[0])
            self.assertEqual(
                Path(calls[0][calls[0].index("--resume") + 1]).name, "checkpoint-10"
            )


if __name__ == "__main__":
    unittest.main()

import json
import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.baseline import ROOT, main


class BaselineTests(unittest.TestCase):
    def test_hylar_can_use_an_in_memory_dataset_loader(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            argv = [
                "baseline",
                "hylar",
                "--checkpoint",
                tmp,
                "--hylar-reasoning",
                "--task",
                "mmvp",
                "--dataset-loader-factory",
                "reader:build",
                "--output",
                tmp,
            ]

            def inspect(command, *, check):
                self.assertIn("methods.hylar.eval_entry", command)
                self.assertEqual(
                    command[command.index("--dataset-loader-factory") + 1],
                    "reader:build",
                )
                self.assertIn("--", command)

            with (
                patch.object(sys, "argv", argv),
                patch("scripts.baseline.subprocess.run", side_effect=inspect),
            ):
                main()

    def test_hylar_reasoning_supports_complete_7b_suite(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            argv = [
                "baseline",
                "hylar",
                "--checkpoint",
                tmp,
                "--hylar-reasoning",
                "--output",
                tmp,
            ]

            def inspect(command, *, check):
                directory = Path(command[command.index("--tasks") + 1])
                configs = {
                    p.stem: json.loads(p.read_text()) for p in directory.glob("*.yaml")
                }
                self.assertIn("tlr_blink_reasoning", configs)
                self.assertIn("tlr_hallusion_reasoning", configs)
                self.assertIn("tlr_vstar_reasoning_direct_attributes", configs)
                self.assertIn("tlr_vstar_reasoning_relative_position", configs)
                self.assertEqual(len(configs), 10)
                for config in configs.values():
                    self.assertRegex(
                        config["dataset_kwargs"]["revision"], r"^[0-9a-f]{40}$"
                    )

            with (
                patch.object(sys, "argv", argv),
                patch("scripts.baseline.subprocess.run", side_effect=inspect),
            ):
                main()

    def test_hylar_reasoning_rejects_an_unsupported_task(self):
        argv = [
            "baseline",
            "hylar",
            "--hylar-reasoning",
            "--task",
            "unsupported",
            "--output",
            "unused",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch(
                "scripts.baseline.tomllib.loads",
                return_value={"hylar": {"tasks_7b": ["unsupported"]}},
            ),
            patch("scripts.baseline.subprocess.run") as run,
            self.assertRaises(SystemExit),
        ):
            main()
        run.assert_not_called()

    def test_hylar_checkpoint_uses_canvas_decoder_and_selected_task(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text(
                json.dumps(
                    {
                        "canvas_id": 3,
                        "canvas_start_id": 4,
                        "canvas_end_id": 5,
                    }
                )
            )
            argv = [
                "baseline",
                "hylar",
                "--checkpoint",
                tmp,
                "--hylar-steps",
                "16",
                "--hylar-deterministic",
                "--task",
                "vstar_bench",
                "--output",
                tmp,
            ]

            def inspect(command, *, check, env):
                self.assertEqual(env["SGLANG_EXTERNAL_MODEL_PACKAGE"], "methods.hylar")
                self.assertIn("max_new_tokens=1024,temperature=0", command)
                self.assertEqual(
                    {
                        p.stem
                        for p in Path(command[command.index("--tasks") + 1]).glob(
                            "*.yaml"
                        )
                    },
                    {"vstar_bench"},
                )
                self.assertIn(
                    '"hylar_steps":16', command[command.index("--model_args") + 1]
                )
                self.assertIn(
                    "enable_deterministic_inference=True",
                    command[command.index("--model_args") + 1],
                )

            with (
                patch.object(sys, "argv", argv),
                patch("scripts.baseline.subprocess.run", side_effect=inspect),
            ):
                main()

    def test_hylar_reasoning_prompt_selects_separate_task(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            argv = [
                "baseline",
                "hylar",
                "--checkpoint",
                tmp,
                "--hylar-reasoning",
                "--task",
                "vstar_bench",
                "--output",
                tmp,
            ]

            def inspect(command, *, check):
                directory = Path(command[command.index("--tasks") + 1])
                self.assertEqual(
                    {p.stem for p in directory.glob("*.yaml")}, {"tlr_vstar_reasoning"}
                )
                self.assertIn("max_new_tokens=1024,temperature=0", command)

            with (
                patch.object(sys, "argv", argv),
                patch("scripts.baseline.subprocess.run", side_effect=inspect),
            ):
                main()

    def test_hylar_reasoning_prompt_selects_hrbench_task(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            argv = [
                "baseline",
                "hylar",
                "--checkpoint",
                tmp,
                "--hylar-reasoning",
                "--task",
                "tlr_hrbench4k_local",
                "--output",
                tmp,
            ]

            def inspect(command, *, check):
                directory = Path(command[command.index("--tasks") + 1])
                self.assertEqual(
                    {p.stem for p in directory.glob("*.yaml")},
                    {"tlr_hrbench4k_reasoning"},
                )

            with (
                patch.object(sys, "argv", argv),
                patch("scripts.baseline.subprocess.run", side_effect=inspect),
            ):
                main()

    def test_lut_core_uses_student_decoder_and_preserves_answer_budget(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp)
            (model / "config.json").write_text("{}")
            tokens = [
                {"content": "<latent>", "id": 151665, "special": True},
                {"content": "</latent>", "id": 151666, "special": True},
            ]
            (model / "tokenizer.json").write_text(json.dumps({"added_tokens": tokens}))
            argv = [
                "baseline",
                "lut",
                "--lut-core",
                "--lut-steps",
                "8",
                "--checkpoint",
                tmp,
                "--output",
                tmp,
                "--nccl-port",
                "23081",
            ]

            def inspect(command, *, check, env):
                self.assertTrue(check)
                self.assertEqual(env["SGLANG_EXTERNAL_MODEL_PACKAGE"], "methods.lut")
                self.assertIn("max_new_tokens=42,temperature=0", command)
                self.assertIn(
                    "nccl_port=23081", command[command.index("--model_args") + 1]
                )
                directory = Path(command[command.index("--tasks") + 1])
                self.assertEqual(
                    {p.stem for p in directory.glob("*.yaml")},
                    {
                        "vstar_bench",
                        "tlr_hrbench4k_local",
                        "tlr_hrbench8k_local",
                        "mmerealworld_lite",
                    },
                )

            with (
                patch.object(sys, "argv", argv),
                patch("scripts.baseline.subprocess.run", side_effect=inspect) as run,
            ):
                main()
                run.assert_called_once()

    def test_paper_commands(self):
        recipes = tomllib.loads((ROOT / "recipes/benchmarks.toml").read_text())
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "config.json").write_text("{}")
            for paper, recipe in recipes.items():
                for variant, tasks in recipe.items():
                    if variant.startswith("tasks_"):
                        size = variant.removeprefix("tasks_")
                        with self.subTest(paper=paper, size=size):
                            self.check_command(paper, size, tasks, tmp)

    def check_command(self, paper, size, tasks, tmp):
        def inspect(command, *, check):
            self.assertTrue(check)
            self.assertIn("--fail_on_error", command)
            directory = Path(command[command.index("--tasks") + 1])
            self.assertEqual({p.stem for p in directory.glob("*.yaml")}, set(tasks))
            for task in tasks:
                config = json.loads((directory / f"{task}.yaml").read_text())
                self.assertEqual(config["task"], task)
                self.assertRegex(
                    config["dataset_kwargs"]["revision"], r"^[0-9a-f]{40}$"
                )
            args = command[command.index("--model_args") + 1]
            if paper in {"lvr", "hylar"}:
                config = json.loads(args.split("mm_process_config=")[1])
                maximum = 5120 if paper == "lvr" else 16384
                self.assertEqual(
                    config["image"]["size"],
                    {
                        "shortest_edge": 128 * 28**2,
                        "longest_edge": maximum * 28**2,
                    },
                )

        argv = ["baseline", paper, "--size", size, "--checkpoint", tmp, "--output", tmp]
        with (
            patch.object(sys, "argv", argv),
            patch("scripts.baseline.subprocess.run", side_effect=inspect) as run,
        ):
            main()
            run.assert_called_once()

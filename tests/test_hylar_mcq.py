import unittest
from pathlib import Path
from unittest.mock import patch

from lmms_eval.tasks import TaskManager
from lmms_eval.utils import load_yaml_config
from PIL import Image

from tasks.blink import reasoning as blink
from tasks.hallusion import reasoning as hallusion
from tasks.mmstar import reasoning as mmstar
from tasks.mmvp import reasoning as mmvp
from tasks.seedbench_2_plus import reasoning as seed


class ReasoningTasksTests(unittest.TestCase):
    def test_blink_group_expands_with_pinned_data_and_reasoning(self):
        class FakeTask:
            def __init__(self, *, config, model_name):
                self.config = config

        manager = TaskManager(
            include_path=str(Path(__file__).resolve().parents[1] / "tasks")
        )
        with patch("lmms_eval.tasks.ConfigurableTask", FakeTask):
            groups = manager.load_task_or_group(
                [
                    {
                        "task": "tlr_blink_reasoning",
                        "dataset_kwargs": {"revision": "pinned"},
                    }
                ]
            )
        tasks = next(iter(groups.values()))
        self.assertEqual(len(tasks), 14)
        for task in tasks.values():
            self.assertEqual(task.config["dataset_kwargs"]["revision"], "pinned")
            self.assertEqual(task.config["doc_to_text"].__name__, "question")
            self.assertEqual(
                Path(task.config["process_results"].__code__.co_filename).parent.name,
                "blink",
            )

    def test_blink_prompt_and_score_use_final_answer(self):
        doc = {
            "prompt": "Which? A. first B. second",
            "choices": ["first", "second"],
            "answer": "(B)",
            "idx": 1,
            "sub_task": "Counting",
            "image_1": Image.new("RGB", (2, 2)),
        }
        self.assertIn("<think>", blink.question(doc))
        self.assertEqual(len(blink.messages(doc)[0]["content"]), 2)
        self.assertTrue(
            blink.score(doc, ["<think>A</think><answer>B</answer>"])["blink_acc"][
                "is_correct"
            ]
        )
        self.assertFalse(
            blink.score(doc, ["<think>B</think><answer>unknown</answer>"])["blink_acc"][
                "is_correct"
            ]
        )

    def test_hallusion_unknown_is_wrong_and_groups_require_all_correct(self):
        doc = {
            "question": "Is it visible?",
            "gt_answer": "0",
            "category": "VD",
            "subcategory": "x",
            "set_id": 1,
            "question_id": 2,
            "figure_id": 3,
        }
        self.assertIn("<think>", hallusion.question(doc))
        good = hallusion.score(doc, ["<think>yes</think><answer>no</answer>"])["aAcc"]
        unknown = hallusion.score(doc, ["<think>no</think><answer>unknown</answer>"])[
            "aAcc"
        ]
        self.assertTrue(good["correct"])
        self.assertFalse(unknown["correct"])
        self.assertEqual(hallusion.answer_accuracy([good, unknown]), 0.5)
        self.assertEqual(hallusion.question_accuracy([good, unknown]), 0)
        self.assertEqual(hallusion.figure_accuracy([good, unknown]), 0)

    def test_configs_load_their_own_scoring_functions(self):
        root = Path(__file__).resolve().parents[1] / "tasks"
        for task in ("mmstar", "mmvp", "seedbench_2_plus"):
            with self.subTest(task=task):
                config = load_yaml_config(yaml_path=str(root / task / "reasoning.yaml"))
                self.assertEqual(
                    Path(config["process_results"].__code__.co_filename).parent.name,
                    task,
                )

    def test_seed_scores_only_final_answer(self):
        doc = {
            "question": "Which?",
            "choice_A": "first",
            "choice_B": "second",
            "choice_C": "third",
            "choice_D": "fourth",
            "answer": "B",
            "question_image_type": "chart",
            "question_id": 1,
        }
        self.assertIn("<think>", seed.question(doc))
        result = seed.score(doc, ["<think>A</think><answer>B</answer>"])
        self.assertEqual(result["seedbench_2_plus_all"]["pred"], "B")
        result = seed.score(doc, ["<think>B</think><answer>unknown</answer>"])
        self.assertEqual(result["seedbench_2_plus_all"]["pred"], "")

    def test_mmstar_scores_final_answer_not_thought(self):
        doc = {
            "question": "Which? A. first B. second",
            "answer": "B",
            "index": 1,
            "category": "math",
            "l2_category": "geometry",
        }
        self.assertIn("<think>", mmstar.question(doc))
        self.assertEqual(
            mmstar.score(doc, ["<think>A</think><answer>B</answer>"])["average"][
                "score"
            ],
            1,
        )
        self.assertEqual(
            mmstar.score(doc, ["<think>B</think><answer>unknown</answer>"])["average"][
                "score"
            ],
            0,
        )

    def test_mmvp_keeps_options_and_pair_metric(self):
        doc = {
            "Question": "Which?",
            "Options": "(a) first (b) second",
            "Correct Answer": "(b)",
            "Index": 1,
        }
        self.assertIn("first", mmvp.question(doc))
        result = mmvp.score(doc, ["<think>A</think><answer>B</answer>"])
        self.assertTrue(result["mmvp_accuracy"]["is_correct"])
        self.assertEqual(result["mmvp_pair_accuracy"]["pair_index"], 0)
        result = mmvp.score(doc, ["<think>B</think><answer>unknown</answer>"])
        self.assertFalse(result["mmvp_accuracy"]["is_correct"])


if __name__ == "__main__":
    unittest.main()

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import datasets

from methods.hylar import eval_entry


class EvaluationEntryTests(unittest.TestCase):
    def test_explicit_media_columns_are_removed_only_from_result_documents(self):
        dataset = datasets.Dataset.from_dict({"question": ["q"], "image": ["encoded"]})
        task = SimpleNamespace(
            DATASET_PATH="example",
            config=SimpleNamespace(process_results_use_image=False),
            dataset=datasets.DatasetDict({"test": dataset}),
            dataset_no_image=datasets.DatasetDict({"test": dataset}),
        )
        eval_entry._strip_media(task, {"example": ["image"]})
        self.assertIn("image", task.dataset["test"].column_names)
        self.assertNotIn("image", task.dataset_no_image["test"].column_names)
        task.config.process_results_use_image = True
        with self.assertRaisesRegex(ValueError, "needed"):
            eval_entry._strip_media(task, {"example": ["image"]})

    def test_loader_is_used_and_provenance_is_recorded(self):
        class Loader:
            fingerprint = "a" * 64

            def __init__(self):
                self.provenance = {}

            def __call__(self, path):
                self.provenance[path] = "b" * 64
                return "in-memory data"

        with TemporaryDirectory() as output:
            source = Path(output) / "reader.py"
            source.write_text("# reader\n")
            loader = Loader()
            module = SimpleNamespace(__file__=str(source), build=lambda: loader)
            argv = [
                "entry",
                "--dataset-loader-factory",
                "sample_reader:build",
                "--",
                "--output_path",
                output,
            ]
            original = datasets.load_dataset

            def evaluate(name, *, run_name):
                self.assertEqual((name, run_name), ("lmms_eval", "__main__"))
                self.assertEqual(datasets.load_dataset("sample"), "in-memory data")
                self.assertEqual(sys.argv[1:], ["--output_path", output])
                raise SystemExit(0)

            with (
                patch.dict(sys.modules, {"sample_reader": module}),
                patch.object(sys, "argv", argv),
                patch.object(eval_entry.runpy, "run_module", side_effect=evaluate),
            ):
                eval_entry.main()
            self.assertIs(datasets.load_dataset, original)
            record = json.loads(
                (Path(output) / "dataset_loader_provenance.json").read_text()
            )
            self.assertEqual(record["loader_fingerprint"], "a" * 64)
            self.assertEqual(record["datasets"], {"sample": "b" * 64})

    def test_loader_must_expose_a_fingerprint(self):
        with TemporaryDirectory() as output:
            source = Path(output) / "reader.py"
            source.write_text("# reader\n")
            module = SimpleNamespace(
                __file__=str(source), build=lambda: lambda *_: None
            )
            with (
                patch.dict(sys.modules, {"sample_reader": module}),
                self.assertRaisesRegex(ValueError, "fingerprint"),
            ):
                eval_entry.load_factory("sample_reader:build")


if __name__ == "__main__":
    unittest.main()

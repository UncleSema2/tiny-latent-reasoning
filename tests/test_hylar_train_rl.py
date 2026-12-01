import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from methods.hylar.train_rl import (
    build_judge_client,
    checkpoint_digest,
    processor_digest,
)


class TrainingRecipeTests(unittest.TestCase):
    def test_external_judge_factory_receives_output_and_rank(self):
        build = Mock(return_value=object())
        with patch.dict(sys.modules, {"judge_fixture": SimpleNamespace(build=build)}):
            client = build_judge_client(
                "judge_fixture:build", output=Path("output"), rank=2
            )
        self.assertIs(client, build.return_value)
        build.assert_called_once_with(output=Path("output"), rank=2)

    def test_digest_covers_model_and_processor_inputs(self):
        with TemporaryDirectory() as output:
            path = Path(output)
            (path / "config.json").write_text("{}")
            weights = path / "model.safetensors"
            weights.write_bytes(b"first")
            tokenizer = path / "tokenizer.json"
            tokenizer.write_text("one")
            initial = checkpoint_digest(path)
            self.assertEqual(initial, checkpoint_digest(path))
            tokenizer.write_text("two")
            self.assertNotEqual(initial, checkpoint_digest(path))
            tokenizer.write_text("one")
            image_config = path / "preprocessor_config.json"
            image_config.write_text("one")
            initial = checkpoint_digest(path)
            image_config.write_text("two")
            self.assertNotEqual(initial, checkpoint_digest(path))
            image_config.write_text("one")
            weights.write_bytes(b"second")
            self.assertNotEqual(initial, checkpoint_digest(path))

    def test_digest_requires_model_weights_and_configuration(self):
        with (
            TemporaryDirectory() as output,
            self.assertRaisesRegex(ValueError, "checkpoint"),
        ):
            checkpoint_digest(output)

    def test_processor_digest_changes_with_its_inputs(self):
        with TemporaryDirectory() as output:
            path = Path(output)
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "processor_config.json",
            ):
                (path / name).write_text("{}")
            initial = processor_digest(path)
            (path / "processor_config.json").write_text('{"changed": true}')
            self.assertNotEqual(initial, processor_digest(path))


if __name__ == "__main__":
    unittest.main()

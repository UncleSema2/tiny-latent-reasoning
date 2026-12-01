import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from transformers import Qwen2_5_VLConfig, Trainer, TrainingArguments

from methods.hylar.canvas import CanvasCompressor
from methods.hylar.model import QwenWithCanvas
from methods.hylar.train import dataset_factory_hash, main
from methods.hylar.trainer import CanvasTrainer, parameter_groups


class ParameterGroupTests(unittest.TestCase):
    def test_optimizer_uses_the_model_supplied_by_trainer(self):
        original, prepared = nn.Linear(3, 3), nn.Linear(3, 3)
        with TemporaryDirectory() as output:
            args = TrainingArguments(output_dir=output, use_cpu=True, report_to="none")
            trainer = CanvasTrainer(model=original, args=args)
            optimizer = trainer.create_optimizer(prepared)
        parameters = {
            id(p) for group in optimizer.param_groups for p in group["params"]
        }
        self.assertEqual(parameters, {id(p) for p in prepared.parameters()})

    def test_sized_iterable_finishes_partial_accumulation_without_repeating(self):
        seen = []

        class Rows(torch.utils.data.IterableDataset):
            def __len__(self):
                return 5

            def __iter__(self):
                for index in range(5):
                    yield {"value": torch.tensor(float(index))}

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.0))

            def forward(self, value):
                seen.extend(value.tolist())
                return {"loss": (self.weight * value).mean()}

        with TemporaryDirectory() as output:
            args = TrainingArguments(
                output_dir=output,
                max_steps=3,
                gradient_accumulation_steps=2,
                per_device_train_batch_size=1,
                use_cpu=True,
                save_strategy="no",
                report_to="none",
                disable_tqdm=True,
                accelerator_config={"dispatch_batches": False},
            )
            Trainer(model=Model(), args=args, train_dataset=Rows()).train()
        self.assertEqual(seen, list(map(float, range(5))))

    def test_dataset_factory_hash_changes_when_reader_changes(self):
        with TemporaryDirectory() as output:
            path = Path(output) / "reader.py"
            path.write_text("version = 1\n")
            with patch.dict(
                sys.modules, {"test_reader": SimpleNamespace(__file__=str(path))}
            ):
                first = dataset_factory_hash("test_reader:load")
                path.write_text("version = 2\n")
                self.assertNotEqual(first, dataset_factory_hash("test_reader:load"))

    def test_training_rejects_mismatched_dataset_before_model_load(self):
        with TemporaryDirectory() as output:
            argv = [
                "train",
                "--data",
                "input",
                "--dataset-factory",
                "dummy:load",
                "--dataset-fingerprint",
                "0" * 64,
                "--output",
                output,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("methods.hylar.train.load_dataset", return_value=object()),
                self.assertRaisesRegex(ValueError, "fingerprint"),
            ):
                main()

    def test_training_rejects_incomplete_dataset_before_model_load(self):
        class Dataset:
            fingerprint = "0" * 64

            def __len__(self):
                return 100

        with TemporaryDirectory() as output:
            argv = [
                "train",
                "--data",
                "input",
                "--dataset-factory",
                "dummy:load",
                "--dataset-fingerprint",
                "0" * 64,
                "--output",
                output,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("methods.hylar.train.load_dataset", return_value=Dataset()),
                self.assertRaisesRegex(ValueError, "row count"),
            ):
                main()

    def test_iterable_loader_preserves_flattened_image_patches(self):
        class Rows(torch.utils.data.IterableDataset):
            def __iter__(self):
                yield {
                    "input_ids": torch.tensor([1, 2]),
                    "pixel_values": torch.ones(8, 4),
                }

        with TemporaryDirectory() as output:
            args = TrainingArguments(
                output_dir=output,
                max_steps=1,
                use_cpu=True,
                per_device_train_batch_size=1,
                report_to="none",
                remove_unused_columns=False,
                accelerator_config={"dispatch_batches": False},
            )
            trainer = CanvasTrainer(
                model=nn.Linear(1, 1),
                args=args,
                train_dataset=Rows(),
                data_collator=lambda rows: rows[0],
            )
            batch = next(iter(trainer.get_train_dataloader()))
            self.assertEqual(tuple(batch["pixel_values"].shape), (8, 4))

    def test_trainer_updates_a_real_small_model(self):
        config = Qwen2_5_VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "bos_token_id": 0,
                "eos_token_id": 2,
                "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 32,
                "fullatt_block_indexes": [0],
            },
            image_token_id=30,
        )
        config.canvas_id, config.canvas_lambda = 29, 0.5
        model = QwenWithCanvas(config)

        class Vision(nn.Module):
            def forward(self, pixels):
                from types import SimpleNamespace

                return SimpleNamespace(last_hidden_state=pixels)

        model.canvas_vision = Vision()
        model.canvas_compressor = CanvasCompressor(16, 32, tokens=2, heads=2, layers=1)
        before = model.canvas_compressor.queries.detach().clone()
        sample = {
            "input_ids": torch.tensor([1, 29, 29, 2]),
            "attention_mask": torch.ones(4),
            "labels": torch.tensor([-100, -100, -100, 2]),
            "canvas_pixel_values": torch.randn(4, 16),
        }

        def collate(rows):
            return {key: torch.stack([row[key] for row in rows]) for key in sample} | {
                "pixel_values": None,
                "image_grid_thw": None,
            }

        with TemporaryDirectory() as output:
            args = TrainingArguments(
                output_dir=output,
                max_steps=1,
                use_cpu=True,
                per_device_train_batch_size=1,
                save_strategy="no",
                report_to="none",
                disable_tqdm=True,
                remove_unused_columns=False,
            )
            CanvasTrainer(
                model=model, args=args, train_dataset=[sample], data_collator=collate
            ).train()
        self.assertFalse(torch.equal(before, model.canvas_compressor.queries))

    def test_canvas_rate_decay_and_frozen_parameters(self):
        model = nn.Module()
        model.language = nn.Linear(3, 3)
        model.canvas_compressor = nn.Linear(3, 3)
        model.canvas_vision = nn.Linear(3, 3)
        model.canvas_vision.requires_grad_(False)
        groups = parameter_groups(
            model, {"language.weight", "canvas_compressor.weight"}, 1e-5, 1e-4, 0.01
        )
        actual = {
            (g["lr"], g["weight_decay"]): {id(p) for p in g["params"]} for g in groups
        }
        self.assertEqual(actual[(1e-5, 0.01)], {id(model.language.weight)})
        self.assertEqual(actual[(1e-5, 0.0)], {id(model.language.bias)})
        self.assertEqual(actual[(1e-4, 0.01)], {id(model.canvas_compressor.weight)})
        self.assertEqual(actual[(1e-4, 0.0)], {id(model.canvas_compressor.bias)})
        self.assertNotIn(id(model.canvas_vision.weight), set.union(*actual.values()))

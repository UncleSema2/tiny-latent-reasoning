import io
import unittest

from PIL import Image

from methods.hylar.data import zebra_messages


class ZebraMessagesTests(unittest.TestCase):
    def test_reasoning_paragraphs_follow_released_preprocessing(self):
        sample = {
            "Question": "q",
            "Text Reasoning Trace": "THOUGHT 1: First\n\nSecond\nThird",
            "Final Answer": "A",
        }
        self.assertEqual(
            zebra_messages(sample)[1]["content"][0]["text"],
            "<think>First Second Third</think>",
        )

    def test_problem_image_reference_in_reasoning_remains_text(self):
        marker = "<image_start>[problem_image_1]<image_end>"
        sample = {
            "Question": "q",
            "Text Reasoning Trace": f"THOUGHT 1: Compare {marker}",
            "Final Answer": "A",
        }
        self.assertIn(marker, zebra_messages(sample)[1]["content"][0]["text"])

    def test_interleaved_images_keep_their_order(self):
        sample = {
            "Question": "Find it <image_start>[problem_image_1]<image_end>",
            "Text Reasoning Trace": "THOUGHT 1: Look. <image_start>[reasoning_image_2]<image_end> THOUGHT 2: Done.",
            "Final Answer": "A",
            "problem_image_1": "input",
            "reasoning_image_2": "intermediate",
        }
        messages = zebra_messages(sample)
        self.assertEqual(messages[0]["content"][1]["image"], "input")
        parts = messages[1]["content"]
        self.assertEqual(
            [x.get("image") for x in parts if x["type"] == "image"], ["intermediate"]
        )
        self.assertEqual(parts[0]["text"], "<think>Look.</think>")
        self.assertEqual(parts[-2]["text"], "<think>Done.</think>")
        self.assertEqual(parts[-1]["text"], "<answer>A</answer>")

    def test_missing_image_is_not_silently_discarded(self):
        sample = {
            "Question": "<image_start>[problem_image_0]<image_end>",
            "Text Reasoning Trace": "",
        }
        with self.assertRaisesRegex(ValueError, "problem_image_0"):
            zebra_messages(sample)

    def test_embedded_images_are_decoded_when_the_selected_row_is_processed(self):
        buffer = io.BytesIO()
        Image.new("RGB", (3, 5), "red").save(buffer, format="PNG")
        sample = {
            "Question": "<image_start>[problem_image_1]<image_end>",
            "problem_image_1": {"bytes": buffer.getvalue(), "path": None},
            "Text Reasoning Trace": "<image_start>[reasoning_image_1]<image_end>",
            "reasoning_image_1": {"bytes": buffer.getvalue(), "path": None},
        }
        user, assistant = zebra_messages(sample)
        images = [
            item["image"]
            for message in (user, assistant)
            for item in message["content"]
            if item["type"] == "image"
        ]
        self.assertEqual([image.size for image in images], [(3, 5), (3, 5)])
        self.assertTrue(all(image.getpixel((0, 0)) == (255, 0, 0) for image in images))


class CanvasBatchTests(unittest.TestCase):
    def test_batch_masks_canvas_and_preserves_image_order(self):
        import re

        import torch

        from methods.hylar.data import CanvasBatch

        class Tokenizer:
            pad_token_id = 0

            def convert_tokens_to_ids(self, token):
                return {"<|canvas|>": 3}[token]

            def encode(self, text, add_special_tokens=False):
                symbols = {"<|canvas|>": 3, "<|canvas_start|>": 4, "<|canvas_end|>": 5}
                return [
                    symbols.get(piece, 6)
                    for piece in re.findall(r"<\|canvas(?:_start|_end)?\|>|.", text)
                ]

        class Processor:
            tokenizer = Tokenizer()

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def __call__(self, *, images, **kwargs):
                result = {"input_ids": torch.tensor([[1, 2]])}
                if images:
                    result.update(
                        pixel_values=torch.tensor(images)[:, None],
                        image_grid_thw=torch.tensor([[1, 2, 2]] * len(images)),
                    )
                return result

        class CanvasProcessor:
            def __call__(self, *, images, **kwargs):
                return {"pixel_values": torch.tensor(images)[:, None]}

        batch = CanvasBatch(Processor(), CanvasProcessor(), canvas_tokens=2)(
            [
                {
                    "Question": "Text",
                    "Text Reasoning Trace": "<image_start>[reasoning_image_1]<image_end>",
                    "reasoning_image_1": 42,
                    "Final Answer": "A",
                },
                {
                    "Question": "<image_start>[problem_image_1]<image_end>",
                    "problem_image_1": 17,
                    "Text Reasoning Trace": "THOUGHT 1: done",
                    "Final Answer": "B",
                },
            ]
        )
        self.assertEqual(batch["canvas_pixel_values"].flatten().tolist(), [42])
        self.assertEqual(batch["pixel_values"].flatten().tolist(), [17])
        self.assertEqual((batch["input_ids"] == 3).sum().item(), 2)
        self.assertTrue((batch["labels"][batch["input_ids"] == 3] == -100).all())
        self.assertTrue((batch["labels"][:, :2] == -100).all())
        self.assertTrue((batch["labels"][~batch["attention_mask"]] == -100).all())

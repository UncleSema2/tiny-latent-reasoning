"""Convert Zebra-CoT traces into ordered HyLaR training messages."""

import re
from io import BytesIO

from PIL import Image

_PROBLEM_IMAGE = re.compile(r"<image_start>\[(problem_image_\d+)\]<image_end>")
_REASONING_IMAGE = re.compile(r"<image_start>\[(reasoning_image_\d+)\]<image_end>")
_THOUGHT = re.compile(r"THOUGHT \d+:\s*")


def _thought(text):
    text = _THOUGHT.sub("", text.strip())
    return text.replace("\n\n", " ").replace("\n", " ")


def _image(sample, name):
    if name not in sample or sample[name] is None:
        raise ValueError(f"Missing referenced image: {name}")
    value = sample[name]
    if isinstance(value, dict):
        payload = value.get("bytes")
        if payload is None:
            raise ValueError(f"Missing embedded image: {name}")
        with Image.open(BytesIO(payload)) as image:
            value = image.convert("RGB")
    return {"type": "image", "image": value}


def zebra_messages(sample):
    """Preserve reasoning-image order and reject dangling image references."""
    question = sample["Question"]
    problem_images = _PROBLEM_IMAGE.findall(question)
    user = [{"type": "text", "text": _PROBLEM_IMAGE.sub("", question)}]
    user.extend(_image(sample, name) for name in problem_images)

    assistant = []
    trace = sample["Text Reasoning Trace"]
    cursor = 0
    for match in _REASONING_IMAGE.finditer(trace):
        text = _thought(trace[cursor : match.start()])
        if text:
            assistant.append(
                {
                    "type": "text",
                    "text": f"<think>{text}</think>",
                }
            )
        name = match.group(1)
        assistant.extend(
            (
                {"type": "text", "text": "\n"},
                _image(sample, name),
                {"type": "text", "text": "\n"},
            )
        )
        cursor = match.end()
    text = _thought(trace[cursor:])
    if text:
        assistant.append({"type": "text", "text": f"<think>{text}</think>"})
    assistant.append(
        {"type": "text", "text": f"<answer>{sample.get('Final Answer', '')}</answer>"}
    )
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": assistant},
    ]


class CanvasBatch:
    """Prepare Qwen inputs and teacher-forced canvas targets."""

    def __init__(self, processor, canvas_processor, canvas_tokens=8):
        self.processor = processor
        self.canvas_processor = canvas_processor
        self.canvas_tokens = canvas_tokens
        self.canvas_id = processor.tokenizer.convert_tokens_to_ids("<|canvas|>")

    def __call__(self, rows):
        import torch
        from torch.nn.utils.rnn import pad_sequence

        token_rows, label_rows, image_pixels, image_grids, canvas_images = (
            [],
            [],
            [],
            [],
            [],
        )
        for row in rows:
            user, assistant = zebra_messages(row)
            images = [
                item["image"] for item in user["content"] if item["type"] == "image"
            ]
            prompt = self.processor.apply_chat_template(
                [user], tokenize=False, add_generation_prompt=True
            )
            encoded = self.processor(
                text=[prompt], images=images or None, return_tensors="pt"
            )
            prefix = encoded["input_ids"][0]
            if images:
                image_pixels.append(encoded["pixel_values"])
                image_grids.append(encoded["image_grid_thw"])
            pieces = []
            for item in assistant["content"]:
                if item["type"] == "image":
                    canvas_images.append(item["image"])
                    pieces.append(
                        "<|canvas_start|>"
                        + "<|canvas|>" * self.canvas_tokens
                        + "<|canvas_end|>"
                    )
                else:
                    pieces.append(item["text"])
            target = self.processor.tokenizer.encode(
                "".join(pieces) + "<|im_end|>\n", add_special_tokens=False
            )
            target = torch.tensor(target, dtype=prefix.dtype)
            labels = target.clone()
            labels[labels == self.canvas_id] = -100
            token_rows.append(torch.cat((prefix, target)))
            label_rows.append(torch.cat((torch.full_like(prefix, -100), labels)))
        lengths = torch.tensor([len(row) for row in token_rows])
        tokens = pad_sequence(
            token_rows,
            batch_first=True,
            padding_value=self.processor.tokenizer.pad_token_id,
        )
        result = {
            "input_ids": tokens,
            "attention_mask": torch.arange(tokens.shape[1])[None, :] < lengths[:, None],
            "labels": pad_sequence(label_rows, batch_first=True, padding_value=-100),
            "pixel_values": torch.cat(image_pixels) if image_pixels else None,
            "image_grid_thw": torch.cat(image_grids) if image_grids else None,
            "canvas_pixel_values": self.canvas_processor(
                images=canvas_images, do_convert_rgb=True, return_tensors="pt"
            )["pixel_values"]
            if canvas_images
            else None,
        }
        return result

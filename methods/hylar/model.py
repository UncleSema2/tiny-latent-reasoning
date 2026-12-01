"""Qwen visual-language model with teacher-forced visual canvases."""

import torch
from torch.nn import functional as F
from transformers import Qwen2_5_VLForConditionalGeneration
from transformers.conversion_mapping import (
    get_checkpoint_conversion_mapping,
    register_checkpoint_conversion_mapping,
)

from methods.hylar.canvas import canvas_loss


class QwenWithCanvas(Qwen2_5_VLForConditionalGeneration):
    def forward(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        image_grid_thw,
        labels,
        canvas_pixel_values,
    ):
        image_features = (
            self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            if pixel_values is not None
            else None
        )
        canvas_mask = input_ids == self.config.canvas_id
        embeddings = self.get_input_embeddings()(input_ids)
        any_canvas = canvas_pixel_values is not None
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            present = torch.tensor(int(any_canvas), device=embeddings.device)
            torch.distributed.all_reduce(present, op=torch.distributed.ReduceOp.MAX)
            any_canvas = bool(present.item())
        if canvas_pixel_values is not None:
            with torch.no_grad():
                patches = self.canvas_vision(canvas_pixel_values).last_hidden_state
            canvas = self.canvas_compressor(patches).reshape(-1, embeddings.size(-1))
            if canvas.shape[0] != canvas_mask.sum().item():
                raise ValueError("Canvas token and image feature counts do not match")
            embeddings[canvas_mask] = canvas.to(embeddings.dtype)
        elif canvas_mask.any():
            raise ValueError("Canvas tokens require intermediate images")
        elif any_canvas:
            # Every rank must traverse the compressor in the same backward
            # order, even when its example has no intermediate image.
            patches = embeddings.new_zeros(
                (1, 1, self.canvas_compressor.queries.shape[-1])
            )
            anchor = self.canvas_compressor(patches).sum() * 0
            embeddings = embeddings + anchor.to(embeddings.dtype)

        hidden = self.model(
            input_ids=input_ids,
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=(input_ids == self.config.image_token_id).int(),
            mm_encoder_outputs={"image": image_features}
            if image_features is not None
            else None,
            use_cache=False,
        ).last_hidden_state
        supervised = labels[:, 1:] != -100
        ce = F.cross_entropy(
            self.lm_head(hidden[:, :-1][supervised]).float(), labels[:, 1:][supervised]
        )
        mse = canvas_loss(hidden.float(), embeddings.float(), canvas_mask)
        return {
            "loss": ce + self.config.canvas_lambda * mse,
            "ce": ce.detach(),
            "mse": mse.detach(),
        }


register_checkpoint_conversion_mapping(
    QwenWithCanvas.__name__,
    get_checkpoint_conversion_mapping(Qwen2_5_VLForConditionalGeneration.__name__),
)

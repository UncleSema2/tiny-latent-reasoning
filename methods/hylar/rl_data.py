"""Prepare grouped image-question prompts for HyLaR reinforcement learning."""

import hashlib
import inspect
import math

import torch
from PIL import Image

from methods.hylar.depo import select_round_groups


def messages(row):
    """Build the released system prompt and single-image user message."""
    if len(row["images"]) != 1 or "<image>" in row["question"]:
        raise ValueError(
            "HyLaR RL expects exactly one image and no extra image markers"
        )
    return [
        {"role": "system", "content": "\nYou are a helpful assistant.\n"},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": row["images"][0]},
                {"type": "text", "text": row["question"].rstrip()},
            ],
        },
    ]


def prepared_image_size(width, height, min_pixels=128 * 28**2, max_pixels=4000 * 28**2):
    """Compute the paper's image-area resize without decoding image pixels."""
    if width < 1 or height < 1 or not 0 < min_pixels <= max_pixels:
        raise ValueError("Positive image dimensions and valid area limits are required")
    area = width * height
    target = (
        max_pixels if area > max_pixels else min_pixels if area < min_pixels else None
    )
    if target is not None:
        factor = math.sqrt(target / area)
        return int(width * factor), int(height * factor)
    return width, height


def prepare_image(image, min_pixels=128 * 28**2, max_pixels=4000 * 28**2):
    """Apply the paper's image-area limits before processor resizing."""
    if not isinstance(image, Image.Image):
        raise TypeError("An image is required")
    size = prepared_image_size(image.width, image.height, min_pixels, max_pixels)
    if size != image.size:
        image = image.resize(size)
    return image if image.mode == "RGB" else image.convert("RGB")


def prompt_token_count(row, processor):
    """Count processor prompt tokens without materializing image pixel tensors."""
    text = processor.apply_chat_template(
        messages(row), tokenize=False, add_generation_prompt=True
    )
    tokens = processor.tokenizer(text, add_special_tokens=False)["input_ids"]
    if tokens.count(processor.image_token_id) != 1:
        raise ValueError("Prompt must contain exactly one image placeholder")
    image = row["images"][0]
    width, height = prepared_image_size(image.width, image.height)
    image_processor = processor.image_processor
    patches = image_processor.get_number_of_image_patches(height, width)
    return len(tokens) - 1 + patches // image_processor.merge_size**2


def preprocessing_fingerprint():
    """Fingerprint the prompt and image preparation used by the audit."""
    functions = (
        messages,
        prepared_image_size,
        prepare_image,
        prompt_token_count,
        RolloutBatch.__call__,
    )
    source = "\n".join(inspect.getsource(function) for function in functions)
    return hashlib.sha256(source.encode()).hexdigest()


class RolloutBatch:
    """Tokenize prompts and repeat each one for a group of sampled responses."""

    def __init__(self, processor, group_size=8, max_prompt_length=8192):
        if group_size < 2 or max_prompt_length < 1:
            raise ValueError("Invalid rollout group size or prompt length")
        self.processor = processor
        self.group_size = group_size
        self.max_prompt_length = max_prompt_length

    def __call__(self, rows):
        if not rows:
            raise ValueError("At least one prompt is required")
        texts, images = [], []
        for row in rows:
            text = self.processor.apply_chat_template(
                messages(row), tokenize=False, add_generation_prompt=True
            )
            texts.append(text)
            images.append(prepare_image(row["images"][0]))
        tokenizer = self.processor.tokenizer
        padding_side = tokenizer.padding_side
        try:
            tokenizer.padding_side = "left"
            result = self.processor(
                text=texts,
                images=images,
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            )
        finally:
            tokenizer.padding_side = padding_side
        if (result["attention_mask"].sum(dim=1) > self.max_prompt_length).any():
            raise ValueError("Prompt exceeds the configured maximum length")
        pixels = result.get("pixel_values")
        grids = result.get("image_grid_thw")
        if (pixels is None) != (grids is None):
            raise ValueError("Image patches and grids must be provided together")
        repeated = {
            key: value.repeat_interleave(self.group_size, dim=0)
            if isinstance(value, torch.Tensor)
            and value.ndim
            and value.shape[0] == len(rows)
            and key != "pixel_values"
            else value
            for key, value in result.items()
        }
        if pixels is not None:
            if grids.shape != (len(rows), 3) or (grids <= 0).any():
                raise ValueError("Image grids must match the input prompts")
            sizes = grids.prod(dim=1).tolist()
            offsets = [0]
            for size in sizes:
                offsets.append(offsets[-1] + size)
            if offsets[-1] != pixels.shape[0]:
                raise ValueError("Image grids do not match flattened pixel patches")
            repeated["pixel_values"] = torch.cat(
                [
                    pixels[offsets[index] : offsets[index + 1]]
                    for index in range(len(rows))
                    for _ in range(self.group_size)
                ],
                dim=0,
            )
        return repeated


def replay_batch(prompts, responses, response_mask, states, recorded_mask, indices):
    """Select rollout sequences and their image patches for a replay microbatch."""
    ids = prompts["input_ids"]
    attention = prompts["attention_mask"]
    grids = prompts["image_grid_thw"]
    pixels = prompts["pixel_values"]
    batch = ids.shape[0]
    if (
        ids.ndim != 2
        or attention.shape != ids.shape
        or responses.ndim != 2
        or not responses.shape[1]
        or responses.shape != response_mask.shape
        or responses.shape != recorded_mask.shape
        or states.ndim != 3
        or responses.shape != states.shape[:2]
        or responses.shape[0] != batch
        or grids.shape != (batch, 3)
        or indices.ndim != 1
        or indices.dtype != torch.long
        or not indices.numel()
        or indices.device != ids.device
        or (indices < 0).any()
        or (indices >= batch).any()
    ):
        raise ValueError("Incompatible rollout tensors or sequence indices")
    selected_mask = response_mask.index_select(0, indices).bool()
    selected_recorded = recorded_mask.index_select(0, indices).bool()
    if (
        not selected_mask[:, 0].all()
        or (selected_mask[:, 1:] > selected_mask[:, :-1]).any()
        or (selected_recorded & ~selected_mask).any()
    ):
        raise ValueError("Response masks must be nonempty and right padded")
    length = int(selected_mask.sum(dim=1).max())
    selected_mask = selected_mask[:, :length]
    selected_response = responses.index_select(0, indices)[:, :length]
    selected_states = states.index_select(0, indices)[:, :length]
    selected_recorded = selected_recorded[:, :length]
    selected_prompt = ids.index_select(0, indices)
    selected_attention = attention.index_select(0, indices)
    if (grids <= 0).any():
        raise ValueError("Image grids must have positive dimensions")
    sizes = grids.prod(dim=1).tolist()
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    if offsets[-1] != pixels.shape[0]:
        raise ValueError("Image grids do not match flattened pixel patches")
    selected_pixels = torch.cat(
        [pixels[offsets[i] : offsets[i + 1]] for i in indices.tolist()], dim=0
    )
    return {
        "input_ids": torch.cat((selected_prompt, selected_response), dim=1),
        "attention_mask": torch.cat((selected_attention, selected_mask), dim=1),
        "pixel_values": selected_pixels,
        "image_grid_thw": grids.index_select(0, indices),
        "response_mask": selected_mask,
        "rollout_latents": torch.cat(
            (
                selected_states.new_zeros(*selected_prompt.shape, states.shape[-1]),
                selected_states,
            ),
            dim=1,
        ),
        "recorded_mask": selected_recorded,
        "sequence_indices": indices,
    }


def collect_trajectory_groups(
    prompts,
    responses,
    response_mask,
    states,
    recorded_mask,
    rewards,
    accuracy,
    selected,
    group_ids,
):
    """Move selected rollout groups and their image patches to CPU for exchange."""
    if rewards.ndim != 2 or rewards.shape != accuracy.shape or rewards.shape[1] < 2:
        raise ValueError("Invalid grouped rewards")
    groups, width = rewards.shape
    ids, attention = prompts["input_ids"], prompts["attention_mask"]
    grids, pixels = prompts["image_grid_thw"], prompts["pixel_values"]
    if (
        ids.ndim != 2
        or ids.shape[0] != groups * width
        or attention.shape != ids.shape
        or grids.shape != (groups * width, 3)
        or responses.ndim != 2
        or responses.shape[0] != groups * width
        or responses.shape != response_mask.shape
        or responses.shape != recorded_mask.shape
        or states.ndim != 3
        or states.shape[:2] != responses.shape
        or len(group_ids) != groups
        or selected.ndim != 1
        or selected.dtype != torch.long
    ):
        raise ValueError("Incompatible grouped rollout tensors")
    selected_ids = selected.tolist()
    if len(set(selected_ids)) != len(selected_ids) or any(
        index < 0 or index >= groups for index in selected_ids
    ):
        raise ValueError("Invalid selected group indices")
    if (grids <= 0).any():
        raise ValueError("Image grids must have positive dimensions")
    patch_counts = grids.prod(dim=1).tolist()
    offsets = [0]
    for count in patch_counts:
        offsets.append(offsets[-1] + count)
    if offsets[-1] != pixels.shape[0]:
        raise ValueError("Image grids do not match flattened pixel patches")
    result = []
    for index in selected_ids:
        first, end = index * width, (index + 1) * width
        length = int(response_mask[first:end].sum(dim=1).max())
        if length < 1:
            raise ValueError("Responses must be nonempty")
        result.append(
            {
                "id": group_ids[index],
                "prompts": {
                    "input_ids": ids[first:end].cpu(),
                    "attention_mask": attention[first:end].cpu(),
                    "image_grid_thw": grids[first:end].cpu(),
                    "pixel_values": pixels[offsets[first] : offsets[end]].cpu(),
                },
                "responses": responses[first:end, :length].cpu(),
                "response_mask": response_mask[first:end, :length].cpu(),
                "states": states[first:end, :length].cpu(),
                "recorded_mask": recorded_mask[first:end, :length].cpu(),
                "rewards": rewards[index].cpu(),
                "accuracy": accuracy[index].cpu(),
            }
        )
    return result


def balance_groups(local_groups, *, group=None):
    """Distribute selected CPU trajectory groups evenly, retaining their order.

    Every group is a dictionary with a unique, globally ordered integer ``id``.
    Selection happens before this call; only selected payloads cross the network.
    All participating processes must call this function with the same Gloo
    process group. Its rank order determines the contiguous output partitions.
    """
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    if dist.get_backend(group) != "gloo":
        raise ValueError("Balancing CPU trajectory groups requires Gloo")
    size, rank = dist.get_world_size(group), dist.get_rank(group)

    def on_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.device.type == "cpu"
        if isinstance(value, dict):
            return all(on_cpu(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return all(on_cpu(item) for item in value)
        return True

    ids = [item.get("id") if isinstance(item, dict) else None for item in local_groups]
    local_ok = all(on_cpu(item) for item in local_groups)
    gathered = [None] * size
    dist.all_gather_object(gathered, (ids, local_ok), group=group)
    if not all(cpu for _, cpu in gathered):
        raise ValueError("Trajectory tensors must be on CPU")
    owners = {}
    for owner, (owner_ids, _) in enumerate(gathered):
        for key in owner_ids:
            if not isinstance(key, int) or isinstance(key, bool) or key < 0:
                raise ValueError("Group IDs must be nonnegative integers")
            if key in owners:
                raise ValueError("Group IDs must be globally unique")
            owners[key] = owner
    order = sorted(owners)
    if not order or len(order) % size:
        raise ValueError("Selected group count must be positive and divisible by ranks")
    width = len(order) // size
    local = dict(zip(ids, local_groups, strict=True))
    result = []
    for position, key in enumerate(order):
        source = owners[key]
        target = position // width
        if source == target:
            if rank == source:
                result.append(local[key])
        elif rank == source:
            destination = dist.get_global_rank(group, target) if group else target
            dist.send_object_list([local[key]], dst=destination, group=group)
        elif rank == target:
            origin = dist.get_global_rank(group, source) if group else source
            received = [None]
            dist.recv_object_list(received, src=origin, group=group)
            result.append(received[0])
    return result


def prepare_replay_microbatches(local_groups, microbatch_size, *, group=None):
    """Prepare equal replay microbatches and global rewards from balanced groups.

    Each group contains ``id``, ``prompts``, ``responses``, ``response_mask``,
    ``states``, ``recorded_mask``, ``rewards`` and ``accuracy``. IDs determine
    the shared reward matrix order; response order within each group is retained.
    Errors are shared before returning so no rank starts an update alone.
    """
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    local_error = None
    metadata = []
    try:
        if (
            not local_groups
            or not isinstance(microbatch_size, int)
            or microbatch_size < 1
        ):
            raise ValueError("A positive microbatch size and local groups are required")
        for item in local_groups:
            if (
                not isinstance(item["id"], int)
                or isinstance(item["id"], bool)
                or item["id"] < 0
            ):
                raise ValueError("Group IDs must be nonnegative integers")
            rewards = torch.as_tensor(item["rewards"], dtype=torch.float32)
            accuracy = torch.as_tensor(item["accuracy"], dtype=torch.float32)
            if (
                rewards.ndim != 1
                or rewards.numel() < 2
                or rewards.shape != accuracy.shape
                or rewards.numel() % microbatch_size
                or not torch.isfinite(rewards).all()
                or not torch.isfinite(accuracy).all()
            ):
                raise ValueError("Invalid grouped rewards or microbatch size")
            metadata.append((item["id"], rewards.tolist(), accuracy.tolist()))
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        local_error = str(error)
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        gathered, (metadata, local_error, microbatch_size), group=group
    )
    if any(error is not None for _, error, _ in gathered):
        raise ValueError("Invalid grouped rollout metadata on at least one rank")
    all_metadata = [entry for entries, _, _ in gathered for entry in entries]
    lengths = {len(entry[1]) for entry in all_metadata}
    counts = {len(entries) for entries, _, _ in gathered}
    sizes = {size for _, _, size in gathered}
    ids = [entry[0] for entry in all_metadata]
    if (
        len(lengths) != 1
        or len(counts) != 1
        or len(sizes) != 1
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Ranks must have equally many uniquely identified groups")
    ordered = sorted(all_metadata, key=lambda entry: entry[0])
    positions = {entry[0]: index for index, entry in enumerate(ordered)}
    group_size = lengths.pop()
    rewards = torch.tensor([entry[1] for entry in ordered])
    accuracy = torch.tensor([entry[2] for entry in ordered])
    batches = []
    local_error = None
    try:
        for item in sorted(local_groups, key=lambda value: value["id"]):
            if item["responses"].shape[0] != group_size:
                raise ValueError("Response count does not match grouped rewards")
            for start in range(0, group_size, microbatch_size):
                indices = torch.arange(start, start + microbatch_size)
                batch = replay_batch(
                    item["prompts"],
                    item["responses"],
                    item["response_mask"],
                    item["states"],
                    item["recorded_mask"],
                    indices,
                )
                batch["sequence_indices"] = indices + positions[item["id"]] * group_size
                batches.append(batch)
    except (KeyError, TypeError, ValueError, RuntimeError, IndexError) as error:
        local_error = str(error)
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, local_error, group=group)
    if any(error is not None for error in errors):
        raise ValueError(f"Invalid rollout tensors: {errors}")
    return batches, rewards, accuracy


class RolloutAccumulator:
    """Collect filtered rollout rounds into one balanced DePO update."""

    def __init__(self, target_groups=64, *, group=None):
        dist = torch.distributed
        if not dist.is_available() or not dist.is_initialized():
            raise ValueError("A distributed process group is required")
        if (
            not isinstance(target_groups, int)
            or isinstance(target_groups, bool)
            or target_groups < 1
            or target_groups % dist.get_world_size(group)
        ):
            raise ValueError("Target groups must be positive and divisible by ranks")
        if dist.get_backend(group) != "gloo":
            raise ValueError("Rollout accumulation requires Gloo")
        self.target_groups = target_groups
        self.group = group
        self.groups = []
        self.accepted = 0
        self.consumed = 0

    def add_groups(self, local_groups, *, format_filter=False):
        """Filter individually generated groups together as one rollout round.

        This permits memory-bounded generation while applying the accuracy
        filter and its fallback to the entire round, as in the released trainer.
        Groups contain rewards, accuracy, trajectory tensors and, if requested,
        decoded responses. Every rank must call this method in the same order.
        """
        if self.accepted == self.target_groups:
            raise ValueError("The update already has enough groups")
        dist = torch.distributed
        local_error = None
        metadata = []
        try:
            for item in local_groups:
                scores = torch.as_tensor(item["accuracy"], dtype=torch.float32)
                rewards = torch.as_tensor(item["rewards"], dtype=torch.float32)
                if (
                    scores.ndim != 1
                    or scores.numel() < 2
                    or scores.shape != rewards.shape
                    or not torch.isfinite(scores).all()
                    or not torch.isfinite(rewards).all()
                ):
                    raise ValueError("Invalid grouped scores")
                decoded = item["decoded"] if format_filter else None
                if decoded is not None and len(decoded) != scores.numel():
                    raise ValueError("Invalid decoded group")
                metadata.append((scores.tolist(), decoded))
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            local_error = str(error)
        gathered = [None] * dist.get_world_size(self.group)
        dist.all_gather_object(
            gathered, (metadata, local_error, format_filter), group=self.group
        )
        if any(error is not None for _, error, _ in gathered):
            raise ValueError("Invalid rollout group on at least one rank")
        if len({setting for _, _, setting in gathered}) != 1:
            raise ValueError("All ranks must use the same format filter")
        flattened = [item for entries, _, _ in gathered for item in entries]
        widths = {len(item[0]) for item in flattened}
        if len(widths) != 1:
            raise ValueError("A rollout round needs groups of equal size")
        width = widths.pop()
        decoded = (
            [item[1] for item in flattened]
            if format_filter
            else [[""] * width for _ in flattened]
        )
        selected, fallbacks = select_round_groups(
            torch.tensor([item[0] for item in flattened]),
            decoded,
            self.target_groups - self.accepted,
            format_filter=format_filter,
        )
        rank = dist.get_rank(self.group)
        first = sum(len(entries) for entries, _, _ in gathered[:rank])
        end = first + len(local_groups)
        for index in selected.tolist():
            if first <= index < end:
                record = dict(local_groups[index - first])
                record["id"] = self.consumed + index
                self.groups.append(record)
        self.accepted += selected.numel()
        self.consumed += len(flattened)
        return fallbacks

    def finish(self, microbatch_size):
        """Balance the complete update and return replay batches and rewards."""
        if self.accepted != self.target_groups:
            raise ValueError("The update does not yet have enough groups")
        balanced = balance_groups(self.groups, group=self.group)
        return prepare_replay_microbatches(balanced, microbatch_size, group=self.group)

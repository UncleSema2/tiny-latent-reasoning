"""Export a sharded HyLaR policy as a standard inference checkpoint."""

import os
import uuid
from pathlib import Path

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)


def export_policy(path, model, processor):
    """Gather policy weights and atomically publish a Transformers checkpoint."""
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    path = Path(path)
    staging = [None, None]
    if dist.get_rank() == 0:
        try:
            if path.exists():
                raise FileExistsError(path)
            temporary = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
            temporary.mkdir(parents=True, exist_ok=False)
            staging[0] = str(temporary)
        except OSError as error:
            staging[1] = type(error).__name__
    dist.broadcast_object_list(staging, src=0)
    if staging[1]:
        raise RuntimeError(f"Could not prepare export: {staging[1]}")
    weights = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    result = [None]
    if dist.get_rank() == 0:
        try:
            if not weights or any(not key.startswith("policy.") for key in weights):
                raise ValueError("Unexpected policy state dictionary")
            policy_weights = {
                key.removeprefix("policy."): value for key, value in weights.items()
            }
            model.policy.save_pretrained(
                staging[0], state_dict=policy_weights, safe_serialization=True
            )
            processor.save_pretrained(staging[0])
            os.rename(staging[0], path)
        except Exception as error:  # noqa: BLE001 - prevent peer ranks hanging
            result[0] = type(error).__name__
    dist.broadcast_object_list(result, src=0)
    if result[0]:
        raise RuntimeError(f"Could not publish export: {result[0]}")

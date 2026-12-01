"""Atomic distributed checkpoints for HyLaR RL updates."""

import json
import os
import random
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict


def _gather(value):
    values = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(values, value)
    return values


def _rng_state():
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state):
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state(
        (name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached)
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("Checkpoint requires a CUDA random generator")
        torch.cuda.set_rng_state(state["cuda"])


def save_checkpoint(path, model, optimizer, state):
    """Publish a checkpoint only after all ranks finish writing their state."""
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    path = Path(path)
    rank = dist.get_rank()
    serialized, error = None, None
    try:
        metadata = {"world_size": dist.get_world_size(), "state": state.state_dict()}
        serialized = json.dumps(metadata, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, KeyError) as exc:
        error = type(exc).__name__
    states = _gather((serialized, error))
    if any(item[1] is not None for item in states):
        raise ValueError("Training metadata is invalid on at least one rank")
    if len({item[0] for item in states}) != 1:
        raise ValueError("Training metadata differs between ranks")
    staging = [None, None]
    if rank == 0:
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
        raise RuntimeError(f"Could not prepare checkpoint: {staging[1]}")
    temporary = Path(staging[0])
    model_state, optimizer_state = get_state_dict(model, optimizer)
    dcp.save(
        {"model": model_state, "optimizer": optimizer_state}, checkpoint_id=temporary
    )
    error = None
    try:
        torch.save(_rng_state(), temporary / f"rng-{rank}.pt")
    except (OSError, RuntimeError, TypeError) as exc:
        error = type(exc).__name__
    errors = _gather(error)
    if any(item is not None for item in errors):
        raise RuntimeError(f"Could not save random states: {errors}")
    result = [None]
    if rank == 0:
        try:
            (temporary / "training.json").write_text(serialized + "\n")
            os.rename(temporary, path)
        except OSError as exc:
            result[0] = type(exc).__name__
    dist.broadcast_object_list(result, src=0)
    if result[0]:
        raise RuntimeError(f"Could not publish checkpoint: {result[0]}")


def load_checkpoint(path, model, optimizer, state):
    """Restore a published checkpoint after checking its recipe and world size."""
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    path = Path(path)
    error = None
    try:
        metadata = json.loads((path / "training.json").read_text())
        if metadata["world_size"] != dist.get_world_size():
            raise ValueError("Checkpoint world size does not match")
        state.load_state_dict(metadata["state"])
        rng = torch.load(path / f"rng-{dist.get_rank()}.pt", weights_only=True)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        error = type(exc).__name__
    errors = _gather(error)
    if any(item is not None for item in errors):
        raise ValueError(f"Invalid checkpoint metadata or random state: {errors}")
    model_state, optimizer_state = get_state_dict(model, optimizer)
    dcp.load({"model": model_state, "optimizer": optimizer_state}, checkpoint_id=path)
    set_state_dict(
        model, optimizer, model_state_dict=model_state, optim_state_dict=optimizer_state
    )
    _set_rng_state(rng)

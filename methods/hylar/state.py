"""Checkpointable run metadata for reproducible DePO training."""

import copy
import json


class TrainingState:
    """Store the recipe, completed updates, dataset cursor and judge selection.

    Register this object with Accelerate alongside the model and optimizer;
    Accelerate saves their state and per-rank random number generators.
    """

    def __init__(self, recipe):
        # Round-trip once to reject non-JSON values and detach mutable inputs.
        self.recipe = json.loads(json.dumps(recipe, sort_keys=True, allow_nan=False))
        self.step = 0
        self.dataset_cursor = 0
        self.judge_state = {}

    def state_dict(self):
        return {
            "recipe": copy.deepcopy(self.recipe),
            "step": self.step,
            "dataset_cursor": self.dataset_cursor,
            "judge_state": copy.deepcopy(self.judge_state),
        }

    def load_state_dict(self, state):
        if state["recipe"] != self.recipe:
            raise ValueError("Checkpoint recipe does not match the current run")
        if not isinstance(state["step"], int) or state["step"] < 0:
            raise ValueError("Invalid checkpoint step")
        if not isinstance(state["dataset_cursor"], int) or state["dataset_cursor"] < 0:
            raise ValueError("Invalid checkpoint dataset cursor")
        if not isinstance(state["judge_state"], dict):
            raise TypeError("Invalid checkpoint judge state")
        self.step = state["step"]
        self.dataset_cursor = state["dataset_cursor"]
        self.judge_state = copy.deepcopy(state["judge_state"])

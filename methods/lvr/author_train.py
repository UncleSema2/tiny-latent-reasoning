"""Run the pinned LVR trainer with its local checkpoint backend."""

import json
import os
import runpy
import shutil
import sys
from pathlib import Path
from types import ModuleType

MARKERS = {"<|lvr_start|>", "<|lvr_end|>", "<|lvr|>", "<|lvr_latent_end|>"}
TEXT_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "hidden_act",
    "rope_theta",
    "rope_scaling",
    "rms_norm_eps",
    "max_position_embeddings",
    "attention_dropout",
    "tie_word_embeddings",
    "use_sliding_window",
    "max_window_layers",
)


def install_optional_backend_stubs():
    """The published local recipe does not use either of these incomplete modules."""

    def unavailable(*args, **kwargs):
        raise RuntimeError("This recipe uses adaptive packing and local checkpoints")

    packer = ModuleType("src.dataset.lvr_sft_dataset_packed_fixedToken")
    packer.make_packed_supervised_data_module_lvr_fixedToken = unavailable
    storage = ModuleType("src.s3_checkpoints_lvr")
    storage.OCIFolderCheckpointHandler = unavailable
    storage.create_temp_dir = unavailable
    sys.modules.update({module.__name__: module for module in (packer, storage)})


def check_tokenizer(directory, tokens):
    raw = json.loads((Path(directory) / "tokenizer.json").read_text())
    config = json.loads((Path(directory) / "tokenizer_config.json").read_text())
    for entries in (raw["added_tokens"], config["added_tokens_decoder"].values()):
        flags = {
            entry["content"]: entry["special"]
            for entry in entries
            if entry["content"] in tokens
        }
        if flags != dict.fromkeys(tokens, False):
            raise ValueError(
                f"Normalize the copied tokenizer before training: {directory}"
            )


def prepare_reference(source, destination, normalize):
    state = json.loads((source / "trainer_state.json").read_text())
    if state["global_step"] != 2500:
        raise ValueError(f"Expected the final SFT checkpoint at step 2500: {source}")

    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any(not (source / name).is_file() for name in shards):
        raise ValueError(f"Incomplete SFT checkpoint: {source}")

    temporary = destination.with_name(destination.name + ".preparing")
    temporary.mkdir()
    try:
        for path in source.iterdir():
            if path.is_file() and path.suffix in {".json", ".jinja", ".txt"}:
                shutil.copyfile(path, temporary / path.name)
        for name in shards:
            (temporary / name).symlink_to((source / name).resolve())

        # Transformers 4.51 reads text settings from the root configuration.
        config_file = temporary / "config.json"
        config = json.loads(config_file.read_text())
        text = config.pop("text_config", {})
        if set(text.get("layer_types") or []) - {"full_attention"}:
            raise ValueError("Expected standard attention in the SFT checkpoint")
        for key in TEXT_FIELDS:
            if key in text:
                if key in config and config[key] != text[key]:
                    raise ValueError(f"Conflicting text configuration field: {key}")
                config[key] = text[key]
        config_file.write_text(json.dumps(config, indent=2) + "\n")
        normalize(str(temporary), MARKERS)
        check_tokenizer(temporary, MARKERS)
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main():
    install_optional_backend_stubs()
    stage = os.environ["LVR_AUTHOR_STAGE"]
    if stage == "sft":
        from src.trainer import QwenLVRSFTTrainer

        QwenLVRSFTTrainer.temp_folder = None
        runpy.run_module("src.train.train_lvr", run_name="__main__")
        return

    from src.train import train_grpo
    from src.trainer import QwenGRPOTrainer

    if stage == "prepare-reference":
        source, destination = map(Path, sys.argv[1:])
        prepare_reference(source, destination, train_grpo.normalize_special_tokens)
    elif stage == "grpo":
        QwenGRPOTrainer.temp_folder = None
        train_grpo.normalize_special_tokens = check_tokenizer
        train_grpo.train()
    else:
        raise ValueError(f"Unknown author training stage: {stage}")


if __name__ == "__main__":
    main()

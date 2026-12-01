"""Fingerprint model and processor inputs."""

import hashlib
from pathlib import Path


def checkpoint_digest(path):
    """Hash inference inputs and all weight shards of a local checkpoint."""
    path = Path(path)
    weights = sorted(path.glob("*.safetensors"))
    if not weights or not (path / "config.json").is_file():
        raise ValueError("A local safetensors checkpoint and config are required")
    files = weights + [
        path / name
        for name in (
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "model.safetensors.index.json",
            "chat_template.jinja",
            "generation_config.json",
        )
        if (path / name).is_file()
    ]
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update(file.name.encode() + b"\0")
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def processor_digest(path):
    """Fingerprint the files that determine RL prompt tokenization."""
    path = Path(path)
    required = ("tokenizer.json", "tokenizer_config.json", "processor_config.json")
    if any(not (path / name).is_file() for name in required):
        raise ValueError("The checkpoint must contain its tokenizer and processor")
    names = (*required, "chat_template.jinja")
    digest = hashlib.sha256()
    for name in names:
        file = path / name
        if file.is_file():
            digest.update(name.encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()

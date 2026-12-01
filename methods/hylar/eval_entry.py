"""Run lmms-eval with an optional user-provided in-memory dataset loader."""

import argparse
import hashlib
import importlib
import json
import re
import runpy
import sys
from pathlib import Path

import datasets


def load_factory(name):
    module, separator, function = name.partition(":")
    if not separator or not module or not function:
        raise ValueError("Dataset loader factory must have the form module:function")
    imported = importlib.import_module(module)
    path = Path(imported.__file__)
    loader = getattr(imported, function)()
    if not callable(loader):
        raise TypeError("Dataset loader factory must return a callable")
    if not re.fullmatch(r"[0-9a-f]{64}", getattr(loader, "fingerprint", "")):
        raise ValueError("Dataset loader must expose a SHA-256 fingerprint")
    return loader, hashlib.sha256(path.read_bytes()).hexdigest()


def _strip_media(task, columns_by_dataset):
    columns = columns_by_dataset.get(task.DATASET_PATH, ())
    if columns and getattr(task.config, "process_results_use_image", False):
        raise ValueError("Cannot strip media needed by result processing")
    for split, dataset in task.dataset_no_image.items():
        present = [name for name in columns if name in dataset.column_names]
        if present:
            task.dataset_no_image[split] = dataset.remove_columns(present)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-loader-factory", required=True)
    args, remainder = parser.parse_known_args()
    if remainder and remainder[0] == "--":
        remainder = remainder[1:]
    if "--output_path" not in remainder:
        parser.error("The lmms-eval output path is required")
    output = Path(remainder[remainder.index("--output_path") + 1])
    loader, source_sha = load_factory(args.dataset_loader_factory)
    original = datasets.load_dataset
    datasets.load_dataset = loader
    from lmms_eval.api.task import ConfigurableTask

    download = ConfigurableTask.download

    def download_without_media(task, *positional, **named):
        result = download(task, *positional, **named)
        _strip_media(task, getattr(loader, "media_columns", {}))
        return result

    ConfigurableTask.download = download_without_media
    sys.argv = ["lmms_eval", *remainder]
    try:
        try:
            runpy.run_module("lmms_eval", run_name="__main__")
        except SystemExit as error:
            if error.code not in (None, 0):
                raise
    finally:
        datasets.load_dataset = original
        ConfigurableTask.download = download
    provenance = {
        "factory": args.dataset_loader_factory,
        "factory_sha256": source_sha,
        "loader_fingerprint": getattr(loader, "fingerprint", None),
        "datasets": getattr(loader, "provenance", {}),
    }
    if not provenance["datasets"]:
        raise ValueError("Dataset loader did not record its source manifests")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "dataset_loader_provenance.json"
    if path.exists() and json.loads(path.read_text()) != provenance:
        raise ValueError("Dataset loader provenance changed in an existing evaluation")
    path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

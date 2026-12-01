import gc
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import tests.test_hylar_rollout as rollout_fixtures
from methods.hylar.export import export_policy
from methods.hylar.model import QwenWithCanvas
from methods.hylar.replay import CanvasReplay


class _Processor:
    def save_pretrained(self, path):
        (Path(path) / "processor.json").write_text("{}")


def _worker(rank, directory):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        model = rollout_fixtures.RolloutTests.policy()
        mesh = init_device_mesh("cpu", (2,))
        for layer in model.model.language_model.layers:
            fully_shard(layer, mesh=mesh)
        replay = fully_shard(CanvasReplay(model), mesh=mesh)
        expected = model.model.language_model.layers[
            0
        ].self_attn.q_proj.weight.full_tensor()
        if rank == 0:
            torch.save(expected, Path(directory) / "expected.pt")
        export_policy(Path(directory) / "final", replay, _Processor())
    finally:
        torch.distributed.destroy_process_group()


class ExportTests(unittest.TestCase):
    def test_sharded_model_exports_loadable_transformers_weights(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(_worker, args=(directory,), nprocs=2)
            output = Path(directory) / "final"
            model = QwenWithCanvas.from_pretrained(output, local_files_only=True)
            expected = torch.load(Path(directory) / "expected.pt", weights_only=True)
            torch.testing.assert_close(
                model.model.language_model.layers[0].self_attn.q_proj.weight,
                expected,
                rtol=0,
                atol=0,
            )
            self.assertTrue((output / "processor.json").is_file())
            del model, expected
            gc.collect()


if __name__ == "__main__":
    unittest.main()

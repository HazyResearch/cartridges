import pickle

import torch

from cartridges.train import _prebatched_loader


def test_prebatched_loader_preserves_batches_with_spawn():
    batches = [{"ids": torch.tensor([1, 2])}, {"ids": torch.tensor([3])}]
    loader = _prebatched_loader(batches, sampler=[1, 0])
    loader.multiprocessing_context = "spawn"

    # Fail directly on a local collator instead of waiting for worker startup.
    pickle.dumps(loader.collate_fn)
    first, second = loader
    torch.testing.assert_close(first["ids"], batches[1]["ids"])
    torch.testing.assert_close(second["ids"], batches[0]["ids"])

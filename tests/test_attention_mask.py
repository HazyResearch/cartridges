from types import SimpleNamespace

import pytest
import torch

from cartridges.models.attention import create_block_mask_w_cache


@pytest.mark.parametrize("prompt_len,cache_len", [(15, 128), (129, 0), (128, 128), (5, 3)])
def test_packed_cache_mask(prompt_len, cache_len):
    device = torch.device("cpu")
    seq_ids = torch.arange(prompt_len) % 2
    cache_ids = torch.arange(cache_len) % 2
    cache_ids[:2] = -1
    cache = None
    if cache_len:
        cache = SimpleNamespace(num_tokens=lambda: cache_len, seq_ids=lambda: cache_ids)

    mask = create_block_mask_w_cache(cache, seq_ids, device)
    kv_ids = torch.cat([cache_ids, seq_ids])
    q = torch.arange(prompt_len)[:, None]
    kv = torch.arange(len(kv_ids))[None, :]
    expected = (kv_ids == -1) | ((seq_ids[:, None] == kv_ids) & (kv <= q + cache_len))
    zero = torch.tensor(0)
    torch.testing.assert_close(mask.mask_mod(zero, zero, q, kv), expected)

    # Eager FlexAttention can evaluate the mask on the full last block.
    assert not mask.mask_mod(zero, zero, torch.tensor(prompt_len), zero)
    assert not mask.mask_mod(zero, zero, zero, torch.tensor(len(kv_ids)))

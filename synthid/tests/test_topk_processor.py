"""The top-k SynthID processor gives the same distribution as transformers' stock processor."""

import torch

from synthid_wm.config import WatermarkConfig
from synthid_wm.watermark import build_processor


def test_topk_processor_matches_stock():
    wm = WatermarkConfig(keys=list(range(101, 131)), ngram_len=5)
    torch.manual_seed(0)
    b, v, k = 4, 5000, 40
    full, fast = build_processor(wm), build_processor(wm, candidate_k=k)
    ids = torch.randint(0, v, (b, 8))
    for _ in range(12):                                   # covers the skipped first calls and repeated contexts
        s = torch.randn(b, v) / 0.7
        kth = torch.topk(s, k, dim=1).values[:, -1:]
        s = s.masked_fill(s < kth, float("-inf"))         # what top-k sampling hands the watermark
        pa, pb = torch.softmax(full(ids, s.clone()), 1), torch.softmax(fast(ids, s.clone()), 1)
        assert (pa - pb).abs().max() < 1e-5
        ids = torch.cat([ids, torch.multinomial(pa, 1)], 1)
    ids[:, -6:] = ids[:, -12:-6]                          # force a repeated context
    s = torch.randn(b, v)
    kth = torch.topk(s, k, dim=1).values[:, -1:]
    s = s.masked_fill(s < kth, float("-inf"))
    assert torch.allclose(torch.softmax(full(ids, s.clone()), 1), torch.softmax(fast(ids, s.clone()), 1), atol=1e-5)

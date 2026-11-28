"""Generation speed on one GPU: ms per decoding step and tokens/s by batch size, with no watermark, the stock
transformers SynthID processor and the top-k processor the study uses. The prompts are the longest Hindi
edit prompts of the build (about 5,600 tokens), or a repeated Hindi sentence if the build is missing.

    sbatch promptset/job/bench_gen.sh            # Sharanga, 1 GPU, about 20 min
    python promptset/job/bench_gen.py --batches 1,8,16,32 --steps 128

Every row forces --steps new tokens (min_new_tokens), so the numbers do not depend on when a text ends.
Uses the public demo keys; nothing is written except the printed table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "promptset" / "scripts"))
import generate as G  # noqa: E402
from _common import add_synthid_to_path  # noqa: E402

add_synthid_to_path()
import torch  # noqa: E402
from synthid_wm import PortableSynthIDConfig, load_model  # noqa: E402


def prompts(tok, n: int, edit_file: Path) -> list[str]:
    texts = []
    if edit_file.exists():
        rows = []
        with open(edit_file, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("language") == "hi" and r.get("level") == "L1_proofread":
                    rows.append(r)
        rows.sort(key=lambda r: -int(r.get("input_tokens") or 0))
        texts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True,
                                         **(r.get("chat_template_kwargs") or {})) for r in rows[:n]]
    while len(texts) < n:
        texts.append("कृपया इस अनुच्छेद को सुधारिए। " + "एक छोटा शहर था जहाँ एक पुराना दीपस्तंभ खड़ा था। " * 400)
    return texts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REPO / "promptset" / "config" / "generation.yaml"))
    ap.add_argument("--edit-prompts", default=str(REPO / "work" / "edit" / "edit_prompts.jsonl"))
    ap.add_argument("--batches", default="1,8,16,32")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--variants", default="none,topk,stock")
    args = ap.parse_args()
    cfg, _ = G.load_run_config(args.config)
    gen = cfg.generation
    cuda = torch.cuda.is_available()
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    t0 = time.perf_counter()
    model, tok, device = load_model(cfg.model)
    print(f"{torch.cuda.get_device_name(0) if cuda else 'cpu'}: {cfg.model.model_id} loaded in {time.perf_counter() - t0:.0f} s, "
          f"attn {getattr(model.config, '_attn_implementation', '?')}, torch {torch.__version__}")
    batches = [int(b) for b in args.batches.split(",")]
    texts = prompts(tok, max(batches), Path(args.edit_prompts))
    warm = tok(texts[:1], return_tensors="pt", add_special_tokens=False).to(device)   # CUDA init, kernel choice
    model.generate(**warm, max_new_tokens=4, do_sample=True, pad_token_id=tok.pad_token_id)
    print(f"{'variant':8} {'batch':>5} {'prompt':>7} {'prefill s':>9} {'ms/step':>8} {'tok/s':>7} {'peak GiB':>8}")
    for variant in args.variants.split(","):
        for b in batches:
            enc = tok(texts[:b], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            kw = dict(do_sample=True, temperature=gen.temperature, top_k=gen.top_k, top_p=gen.top_p,
                      pad_token_id=tok.pad_token_id)
            if variant != "none":
                kw["watermarking_config"] = PortableSynthIDConfig.from_watermark_config(
                    cfg.watermark, gen.top_k if variant == "topk" else None)
            cuda and torch.cuda.reset_peak_memory_stats()
            try:
                times = []
                for n in (1, args.steps):                         # 1 step = prefill; the difference = decoding
                    sync()
                    t = time.perf_counter()
                    model.generate(**enc, max_new_tokens=n, min_new_tokens=n, **kw)
                    sync()
                    times.append(time.perf_counter() - t)
                ms = 1000 * (times[1] - times[0]) / (args.steps - 1)
                print(f"{variant:8} {b:5d} {enc['input_ids'].shape[1]:7d} {times[0]:9.2f} {ms:8.1f} "
                      f"{1000 * b / ms:7.0f} {(torch.cuda.max_memory_allocated() if cuda else 0) / 2**30:8.1f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"{variant:8} {b:5d}   OOM", flush=True)
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())

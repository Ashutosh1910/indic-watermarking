"""Load a causal LM and generate SynthID-watermarked text with transformers.

Everything watermark-related is transformers' own code (``SynthIDTextWatermarkingConfig`` and
``SynthIDTextWatermarkLogitsProcessor``), as in https://huggingface.co/blog/synthid-text.
The one change is :class:`PortableSynthIDConfig`, which fixes a device dependence:

transformers draws the random g-value sampling table with ``torch.Generator(device=...)`` on
whatever device generation runs on. CPU, CUDA and MPS generators produce *different* tables
for the same seed, so text watermarked on a Mac (MPS) would not verify on CPU with the same
keys. ``PortableSynthIDConfig`` always draws the table on CPU and then moves it to the model's
device, so the watermark depends only on the config, never on the hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    SynthIDTextWatermarkingConfig,
    SynthIDTextWatermarkLogitsProcessor,
)

from .config import Config, GenerationConfig, ModelConfig, WatermarkConfig


# --------------------------------------------------------------------------- processor


def build_processor(wm: WatermarkConfig, device: str | torch.device = "cpu",
                    candidate_k: int | None = None) -> SynthIDTextWatermarkLogitsProcessor:
    """transformers' SynthID logits processor with a device-independent sampling table.

    ``candidate_k``: compute the watermark only over the top-k scores (TopKSynthIDLogitsProcessor); use the
    sampling top_k, after which every other token already has probability 0. None = the stock processor.
    """
    cls = TopKSynthIDLogitsProcessor if candidate_k else SynthIDTextWatermarkLogitsProcessor
    proc = cls(
        ngram_len=wm.ngram_len,
        keys=list(wm.keys),
        sampling_table_size=wm.sampling_table_size,
        sampling_table_seed=wm.sampling_table_seed,
        context_history_size=wm.context_history_size,
        device=torch.device("cpu"),
        skip_first_ngram_calls=wm.skip_first_ngram_calls,
    )
    if candidate_k:
        proc.candidate_k = int(candidate_k)
    device = torch.device(device)
    if device.type != "cpu":
        proc.sampling_table = proc.sampling_table.to(device)
        proc.keys = proc.keys.to(device)
        proc.device = device
    return proc


class TopKSynthIDLogitsProcessor(SynthIDTextWatermarkLogitsProcessor):
    """transformers' SynthID processor, computing g-values only for the ``candidate_k`` highest scores.

    transformers runs the watermark after temperature / top-k / top-p, so every token outside the top-k
    already has score -inf and probability 0 there; the stock processor still hashes all ~152k vocab
    entries x depth (30) keys at every step ([batch, vocab, depth] int64 tensors). The tournament update only
    mixes tokens with probability > 0, so restricting it to the top-k candidates gives the same distribution
    (up to float summation order) at a fraction of the cost. Tokens outside the candidates get the same
    value the stock processor gives them (finfo.min). Detection is unchanged (it scores the chosen tokens).
    ``candidate_k`` None (or >= vocab) falls back to the stock code.
    """

    candidate_k: int | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.Tensor) -> torch.Tensor:
        k = self.candidate_k
        batch_size, vocab_size = scores.shape
        if not k or k >= vocab_size or self.debug_mode:
            return super().__call__(input_ids, scores)
        self._check_input_ids_shape(input_ids)
        if self.state is None:
            self._init_state(batch_size)
        else:
            self.state.context = torch.concat((self.state.context, input_ids[:, -1:]), dim=1)[:, 1:]
        self.state.num_calls += 1
        if self.skip_first_ngram_calls and self.state.num_calls < self.ngram_len:
            return scores
        top_scores, top_idx = torch.topk(scores, k, dim=1)
        ngram_keys, hash_result_with_just_context = self._compute_keys(self.state.context, top_idx)
        g_values = self.sample_g_values(ngram_keys)
        top_updated = self.update_scores(top_scores, g_values)
        updated_scores = torch.full_like(scores, torch.finfo(top_updated.dtype).min)
        updated_scores.scatter_(1, top_idx, top_updated)
        hash_result_with_just_context = hash_result_with_just_context[:, None]
        is_repeated_context = (self.state.context_history == hash_result_with_just_context).any(dim=1, keepdim=True)
        self.state.context_history = torch.concat(
            (hash_result_with_just_context, self.state.context_history), dim=1)[:, :-1]
        return torch.where(is_repeated_context, input=scores, other=updated_scores)


class PortableSynthIDConfig(SynthIDTextWatermarkingConfig):
    """``SynthIDTextWatermarkingConfig`` whose processor uses a CPU-drawn sampling table.

    Passed to ``model.generate(watermarking_config=...)`` exactly like the base class, so the
    watermark still runs after temperature / top-k / top-p, where transformers places it.
    """

    @classmethod
    def from_watermark_config(cls, wm: WatermarkConfig, candidate_k: int | None = None) -> "PortableSynthIDConfig":
        """``candidate_k``: the sampling top_k (watermark only the top-k candidates, TopKSynthIDLogitsProcessor)."""
        cfg = cls(
            ngram_len=wm.ngram_len,
            keys=list(wm.keys),
            context_history_size=wm.context_history_size,
            sampling_table_seed=wm.sampling_table_seed,
            sampling_table_size=wm.sampling_table_size,
            skip_first_ngram_calls=wm.skip_first_ngram_calls,
        )
        cfg.candidate_k = candidate_k
        return cfg

    def _as_watermark_config(self) -> WatermarkConfig:
        return WatermarkConfig(
            keys=list(self.keys),
            ngram_len=self.ngram_len,
            sampling_table_size=self.sampling_table_size,
            sampling_table_seed=self.sampling_table_seed,
            context_history_size=self.context_history_size,
            skip_first_ngram_calls=self.skip_first_ngram_calls,
        )

    def construct_processor(self, vocab_size: int, device) -> SynthIDTextWatermarkLogitsProcessor:
        proc = build_processor(self._as_watermark_config(), device, getattr(self, "candidate_k", None))
        proc.debug_mode = self.debug_mode
        return proc


# --------------------------------------------------------------------------- devices / loading


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.float32 if device.type == "cpu" else torch.bfloat16
    try:
        return {"float32": torch.float32, "fp32": torch.float32, "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16, "float16": torch.float16, "fp16": torch.float16}[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}") from None


def load_tokenizer(model_id: str):
    """Tokenizer only (a few MB). Enough for verification; no weights are downloaded."""
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(mc: ModelConfig):
    """Model + tokenizer. Weights download lazily into the standard Hugging Face cache."""
    device = resolve_device(mc.device)
    dtype = resolve_dtype(mc.dtype, device)
    tok = load_tokenizer(mc.model_id)
    if device.type == "cuda":   # stream the weights straight to the GPU (no full copy in CPU RAM per process)
        model = AutoModelForCausalLM.from_pretrained(mc.model_id, dtype=dtype, device_map={"": device.index or 0})
    else:
        model = AutoModelForCausalLM.from_pretrained(mc.model_id, dtype=dtype, low_cpu_mem_usage=True)
        model.to(device)
    model.eval()
    return model, tok, device


# --------------------------------------------------------------------------- generation


@dataclass
class Generation:
    prompt: str
    text: str                 # decoded response (special tokens skipped)
    token_ids: list[int]      # response token ids exactly as sampled, up to and incl. EOS
    watermarked: bool


def format_prompt(tok, prompt: str, gen: GenerationConfig) -> str:
    if gen.use_chat_template and getattr(tok, "chat_template", None):
        kwargs = {}
        if not gen.enable_thinking:
            kwargs["enable_thinking"] = False  # Qwen3; other templates ignore unknown kwargs
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, **kwargs
        )
    return prompt


class WatermarkedGenerator:
    """Holds a loaded model and generates with (or without) the SynthID watermark."""

    def __init__(self, cfg: Config, model=None, tokenizer=None, device=None):
        self.cfg = cfg
        if model is None:
            model, tokenizer, device = load_model(cfg.model)
        self.model, self.tokenizer, self.device = model, tokenizer, device

    @property
    def watermarking_config(self) -> PortableSynthIDConfig:
        gen = self.cfg.generation
        return PortableSynthIDConfig.from_watermark_config(self.cfg.watermark, gen.top_k if gen.do_sample else None)

    @torch.no_grad()
    def generate(self, prompts: str | list[str], watermark: bool = True) -> list[Generation]:
        if isinstance(prompts, str):
            prompts = [prompts]
        gen = self.cfg.generation
        if gen.seed is not None:
            torch.manual_seed(gen.seed)
        texts = [format_prompt(self.tokenizer, p, gen) for p in prompts]
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        kwargs = dict(
            max_new_tokens=gen.max_new_tokens,
            do_sample=gen.do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if gen.do_sample:
            kwargs.update(temperature=gen.temperature, top_k=gen.top_k, top_p=gen.top_p)
        if watermark:
            kwargs["watermarking_config"] = self.watermarking_config
        out = self.model.generate(**enc, **kwargs)
        new = out[:, enc["input_ids"].shape[1]:].cpu()
        stop = eos_ids(self.tokenizer, self.model)
        results = []
        for prompt, row in zip(prompts, new.tolist()):
            ids = []
            for t in row:
                ids.append(t)
                if t in stop:
                    break
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            results.append(Generation(prompt=prompt, text=text, token_ids=ids, watermarked=watermark))
        return results


def eos_ids(tok, model=None) -> set[int]:
    """Every token id that ends a response (Qwen3 lists several: <|im_end|>, <|endoftext|>)."""
    ids: set[int] = set()
    for src in (tok.eos_token_id, tok.pad_token_id,
                getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if src is None:
            continue
        ids.update(src if isinstance(src, (list, tuple)) else [src])
    return ids

#!/usr/bin/env python3
"""Per-token entropy of the study model over a dump's saved generations (GPU, no sampling, no keys).

For every generation that was scored (it has a record in ``<dump>/tokens/<stream>.jsonl.gz``), this rebuilds
the exact prompt the job used (chat template of the row's ``messages``, ``enable_thinking`` as in the run
config), appends the saved sampled ``token_ids`` and runs ONE forward pass of the model. At each generated
position it records what the model's next-token distribution looked like at that step:

    ent      entropy of the full distribution (temperature 1), nats
    p1       top-1 probability (temperature 1)
    lp       log-probability of the token that was actually sampled (temperature 1)
    rank     rank of the sampled token (0 = argmax; clipped at 65535)
    ent_s    entropy of the SAMPLING distribution (temperature T, top-k, as in the run), nats
    p1_s     top-1 probability of the sampling distribution
    coll_s   1 - sum(p^2) of the sampling distribution: the chance that two draws differ, i.e. how much room
             a SynthID tournament has to move probability (it can do nothing when the model is certain)
    ps_tok   probability of the sampled token under the sampling distribution (0 if outside the top-k)

``in_topk`` (ps_tok > 0) should be ~100% for the run's own generations: they were sampled from the top-k.
It is logged per batch and written to the runs file as a check that prompts and positions line up.

Nothing about the watermark is needed: SynthID changes which token is picked, not the model's logits, so the
distribution at each step is a function of the prompt and the earlier sampled tokens only.

Output (one file per stream and shard, appended batch by batch with fsync, so a killed job resumes):

    <out>/<stream>.s<i>of<n>.jsonl     one line per generation: stream, id, attempt, language, level,
                                       n (generated tokens), prompt_tokens, prompt_len_ok, and each array
                                       above as base64 little-endian float16 (rank: uint16), length n
    <out>/runs.jsonl                   one line per process run: versions, GPU, rows, tokens, seconds, checks

Read it with ``load_entropy(out_dir)`` (below) or ``from_dump.py entropy`` (the analysis, CPU).

    python promptset/scripts/entropy_pass.py --dump dump/main --out work/entropy --shard 0/2   # GPU 0
    python promptset/scripts/entropy_pass.py --dump dump/main --out work/entropy --limit 40    # timing check

On Sharanga: ``sbatch promptset/job/entropy_job.sh`` (2 GPUs, one shard each, then the analysis).
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import glob
import gzip
import json
import os
import platform
import signal
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

FIELDS_F16 = ("ent", "p1", "lp", "ent_s", "p1_s", "coll_s", "ps_tok")
FIELDS = FIELDS_F16 + ("rank",)
_STOP = False


def log(msg: str) -> None:
    print(f"[{_dt.datetime.now(_dt.timezone.utc).strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- encoding


def enc(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.dtype(dtype).newbyteorder("<")).tobytes()).decode()


def dec(s: str, dtype: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.dtype(dtype).newbyteorder("<"))


def decode_row(r: dict[str, Any]) -> dict[str, Any]:
    out = dict(r)
    for f in FIELDS_F16:
        out[f] = dec(r[f], "f2").astype(np.float32)
    out["rank"] = dec(r["rank"], "u2").astype(np.int32)
    return out


def load_entropy(out_dir: str | Path, streams: Sequence[str] | None = None) -> dict[tuple, dict[str, Any]]:
    """{(stream, id, attempt): row with numpy arrays} from every shard file in ``out_dir``."""
    res: dict[tuple, dict[str, Any]] = {}
    for p in sorted(Path(out_dir).glob("*.s*of*.jsonl")):
        stream = p.name.split(".")[0]
        if streams and stream not in streams:
            continue
        for r in _read_lines(p):
            res[(r["stream"], str(r["id"]), int(r["attempt"]))] = decode_row(r)
    return res


def _read_lines(p: Path) -> Iterator[dict[str, Any]]:
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n") and line.strip():
                yield json.loads(line)


def _repair_tail(p: Path) -> None:
    """Drop a half-written last line (job killed mid-write) so appends stay valid JSONL."""
    if not p.exists() or p.stat().st_size == 0:
        return
    with open(p, "rb+") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 1))
        if f.read(1) == b"\n":
            return
        data = p.read_bytes()
        cut = data.rfind(b"\n") + 1
        f.truncate(cut)
        log(f"{p.name}: dropped a truncated last line ({size - cut} bytes)")


def done_keys(out_dir: Path, stream: str) -> set[tuple]:
    keys = set()
    for p in out_dir.glob(f"{stream}.s*of*.jsonl"):
        for r in _read_lines(p):
            keys.add((str(r["id"]), int(r["attempt"])))
    return keys


# --------------------------------------------------------------------------- inputs


def shard_of(key: str, n: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % n


def scored_keys(dump: Path, stream: str) -> set[tuple]:
    p = dump / "tokens" / f"{stream}.jsonl.gz"
    keys = set()
    if not p.exists():
        return keys
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            # only the two keys: cheap partial parse would be fragile, the file is ~100 MB, json is fine
            r = json.loads(line)
            keys.add((str(r["id"]), int(r.get("attempt") or 0)))
    return keys


def gen_rows(dump: Path, stream: str) -> Iterator[dict[str, Any]]:
    for f in sorted(glob.glob(str(dump / "gen" / stream / "a*.jsonl"))):
        if f.endswith((".runs.jsonl", ".failures.jsonl")):
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def run_settings(dump: Path) -> dict[str, Any]:
    import yaml
    cfg = yaml.safe_load((dump / "config" / "run_config.yaml").read_text(encoding="utf-8"))
    g = cfg.get("generation") or {}
    return {"model_id": cfg["model"]["model_id"], "dtype": cfg["model"].get("dtype", "bfloat16"),
            "temperature": float(g.get("temperature", 1.0)), "top_k": int(g.get("top_k") or 0),
            "top_p": float(g.get("top_p", 1.0)), "enable_thinking": bool(g.get("enable_thinking", False))}


def chat_prompt(tok, row: dict[str, Any], enable_thinking_default: bool) -> str:
    """Exactly generate.chat_prompt (kept here so this script needs no synthid import)."""
    kwargs = {"enable_thinking": enable_thinking_default}
    kwargs.update(row.get("chat_template_kwargs") or {})
    return tok.apply_chat_template(row["messages"], add_generation_prompt=True, tokenize=False, **kwargs)


# --------------------------------------------------------------------------- model


def step_stats(logits, tok_ids, temperature: float, top_k: int) -> dict[str, Any]:
    """Per-position statistics from [n, V] float32 logits and the [n] sampled ids (torch tensors)."""
    import torch
    logp = torch.log_softmax(logits, dim=-1)
    p = logp.exp()
    ent = -(p * logp).sum(-1)
    p1 = p.max(-1).values
    lp_tok = logp.gather(1, tok_ids[:, None])[:, 0]
    tok_logit = logits.gather(1, tok_ids[:, None])
    rank = (logits > tok_logit).sum(-1)
    # sampling distribution: HF applies temperature, then top-k (top_p = 1 in the run)
    k = top_k if 0 < top_k < logits.shape[-1] else logits.shape[-1]
    vals, idx = torch.topk(logits / max(temperature, 1e-6), k, dim=-1)
    lps = torch.log_softmax(vals, dim=-1)
    ps = lps.exp()
    ent_s = -(ps * lps).sum(-1)
    p1_s = ps[:, 0]
    coll_s = 1 - (ps * ps).sum(-1)
    hit = idx == tok_ids[:, None]
    ps_tok = (ps * hit).sum(-1)
    return {"ent": ent, "p1": p1, "lp": lp_tok, "rank": rank.clamp(max=65535), "ent_s": ent_s, "p1_s": p1_s,
            "coll_s": coll_s, "ps_tok": ps_tok}


def is_oom(e: BaseException) -> bool:
    s = str(e)
    return "out of memory" in s.lower() or type(e).__name__ == "OutOfMemoryError"


class Pass:
    def __init__(self, model, device, settings: dict[str, Any], lm_chunk: int):
        self.model, self.device, self.s, self.lm_chunk = model, device, settings, lm_chunk
        self.body = model.get_decoder() if hasattr(model, "get_decoder") else model.model
        self.head = model.get_output_embeddings()

    def run(self, batch: list[dict[str, Any]]) -> list[dict[str, np.ndarray]]:
        """batch items: {"ids": prompt+gen ids, "p": prompt length, "n": generated length}."""
        import torch
        L = max(len(b["ids"]) for b in batch)
        ids = torch.zeros((len(batch), L), dtype=torch.long)
        # Right padding and no attention mask: with causal attention a real token only sees positions before
        # it, which are all real, so the padding after a row's end changes nothing for that row, and the
        # forward keeps the fast causal (flash / memory-efficient) attention path with no L x L mask.
        for i, b in enumerate(batch):
            ids[i, :len(b["ids"])] = torch.tensor(b["ids"])
        ids = ids.to(self.device)
        with torch.inference_mode():
            hidden = self.body(input_ids=ids, use_cache=False).last_hidden_state
            out = []
            for i, b in enumerate(batch):
                P, n = b["p"], b["n"]
                # logits at position t predict token t+1: generated token j (index P+j) comes from position P+j-1
                h = hidden[i, P - 1:P - 1 + n]
                tgt = ids[i, P:P + n]
                parts: dict[str, list] = {f: [] for f in FIELDS}
                for c in range(0, n, self.lm_chunk):
                    lg = self.head(h[c:c + self.lm_chunk]).float()
                    st = step_stats(lg, tgt[c:c + self.lm_chunk], self.s["temperature"], self.s["top_k"])
                    for f in FIELDS:
                        parts[f].append(st[f])
                    del lg
                out.append({f: torch.cat(parts[f]).cpu().numpy() if n else np.zeros(0) for f in FIELDS})
            del hidden
        return out


def plan(items: list[dict[str, Any]], token_budget: int, max_rows: int, solo_len: int) -> list[list[dict]]:
    """Sort by length; pack rows while rows x longest <= token_budget. Rows >= solo_len go alone (long rows
    already fill the GPU, and padding a short row up to them wastes compute)."""
    items = sorted(items, key=lambda x: len(x["ids"]))
    batches, cur = [], []
    for it in items:
        L = len(it["ids"])
        if L >= solo_len:
            batches.append([it])
            continue
        if cur and (len(cur) + 1) * L > token_budget or len(cur) >= max_rows:
            batches.append(cur)
            cur = []
        cur.append(it)
    if cur:
        batches.append(cur)
    # longest first: an OOM shows up at once, and the ETA is conservative
    batches.sort(key=lambda b: -max(len(x["ids"]) for x in b) * len(b))
    return batches


# --------------------------------------------------------------------------- main


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", default="dump/main")
    ap.add_argument("--out", default="work/entropy", help="output folder (keep it out of the dump)")
    ap.add_argument("--streams", default="wm,ctrl")
    ap.add_argument("--all-generations", action="store_true",
                    help="every generation, not only those with a tokens/ record (adds unscored retries/drops)")
    ap.add_argument("--model", help="override the run config's model (HF id or local dir); default: the run's")
    ap.add_argument("--tokenizer", help="default: <dump>/tokenizer if present, else the model")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", help="default: the run's (bfloat16)")
    ap.add_argument("--shard", default="0/1", help="i/n: this process does rows with crc32(stream/id/attempt) %% n == i")
    ap.add_argument("--token-budget", type=int, default=32768, help="padded tokens per forward pass")
    ap.add_argument("--max-rows", type=int, default=32)
    ap.add_argument("--solo-len", type=int, default=4096, help="sequences at least this long run one per pass")
    ap.add_argument("--lm-chunk", type=int, default=2048, help="positions per lm_head chunk (fp32 logits)")
    ap.add_argument("--limit", type=int, help="only this many rows per stream (timing check)")
    ap.add_argument("--ids", help="file with ids to do (one per line), e.g. for a test")
    return ap.parse_args(argv)


def resolve_tokenizer(args, dump: Path, model_id: str) -> str:
    if args.tokenizer:
        return args.tokenizer
    if (dump / "tokenizer" / "tokenizer.json").exists():
        return str(dump / "tokenizer")
    return model_id


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dump, out = Path(args.dump), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    si, sn = (int(x) for x in args.shard.split("/"))
    s = run_settings(dump)
    model_id = args.model or s["model_id"]
    tok = AutoTokenizer.from_pretrained(resolve_tokenizer(args, dump, model_id))
    streams = [x for x in args.streams.split(",") if x]
    only = set(Path(args.ids).read_text().split()) if args.ids else None
    log(f"dump {dump} -> {out}; shard {si}/{sn}; model {model_id}; T={s['temperature']} top_k={s['top_k']} "
        f"enable_thinking={s['enable_thinking']}")

    todo: dict[str, list[dict[str, Any]]] = {}
    total_tok = 0
    for st in streams:
        want = None if args.all_generations else scored_keys(dump, st)
        done = done_keys(out, st)
        rows = []
        for r in gen_rows(dump, st):
            key = (str(r["id"]), int(r.get("attempt") or 0))
            if want is not None and key not in want:
                continue
            if key in done or shard_of(f"{st}/{key[0]}/{key[1]}", sn) != si:
                continue
            if only is not None and key[0] not in only:
                continue
            rows.append(r)
        rows.sort(key=lambda r: (str(r["id"]), int(r.get("attempt") or 0)))
        if args.limit:
            rows = rows[:args.limit]
        todo[st] = rows
        total_tok += sum(int(r["prompt_tokens"]) + int(r["n_new_tokens"]) for r in rows)
        log(f"{st}: {len(rows)} generations to do (done before: {len(done)} in all shards"
            f"{'' if want is None else f', scored in dump: {len(want)}'})")
    if not any(todo.values()):
        log("nothing to do")
        return 0
    log(f"forward tokens to process (prompt + generated): {total_tok:,}")

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    dtype = getattr(torch, args.dtype or s["dtype"]) if (args.dtype or s["dtype"]) != "auto" else "auto"
    if device.type == "cpu" and dtype == torch.bfloat16 and not args.dtype:
        dtype = torch.float32
    log(f"loading {model_id} on {device} ({dtype}) ...")
    kw = {"device_map": {"": device.index or 0}} if device.type == "cuda" else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **kw)
    if device.type != "cuda":
        model.to(device)
    model.eval()
    runner = Pass(model, device, s, args.lm_chunk)

    def on_term(signum, frame):  # noqa: ARG001
        global _STOP
        _STOP = True
        log(f"signal {signum}: stopping after this batch (rows written so far are kept)")
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)

    t0 = time.perf_counter()
    stats = {"rows": 0, "tokens": 0, "gen_tokens": 0, "in_topk": 0, "prompt_len_mismatch": 0, "oom_splits": 0}
    for st, rows in todo.items():
        if not rows or _STOP:
            continue
        path = out / f"{st}.s{si}of{sn}.jsonl"
        _repair_tail(path)
        items = []
        for r in rows:
            prompt = chat_prompt(tok, r, s["enable_thinking"])
            pids = tok(prompt, add_special_tokens=False)["input_ids"]
            gids = [int(x) for x in r["token_ids"]]
            items.append({"row": r, "ids": pids + gids, "p": len(pids), "n": len(gids),
                          "prompt_ok": len(pids) == int(r["prompt_tokens"])})
        batches = plan(items, args.token_budget, args.max_rows, args.solo_len)
        st_tok = sum(len(x["ids"]) for x in items)
        st_t0, st_done = time.perf_counter(), 0
        with open(path, "a", encoding="utf-8") as fout:
            queue = list(batches)
            while queue and not _STOP:
                b = queue.pop(0)
                tb = time.perf_counter()
                try:
                    res = runner.run(b)
                except Exception as e:  # noqa: BLE001
                    if not is_oom(e) or len(b) == 1:
                        raise
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    h = len(b) // 2
                    queue[:0] = [b[:h], b[h:]]
                    stats["oom_splits"] += 1
                    log(f"OOM on {len(b)} rows x {max(len(x['ids']) for x in b)} tokens: split in two")
                    continue
                for it, a in zip(b, res):
                    r = it["row"]
                    rec = {"stream": st, "id": r["id"], "attempt": int(r.get("attempt") or 0),
                           "language": r.get("language"), "level": r.get("level"), "n": it["n"],
                           "prompt_tokens": it["p"], "prompt_len_ok": it["prompt_ok"]}
                    for f in FIELDS_F16:
                        rec[f] = enc(a[f].astype(np.float16), "f2")
                    rec["rank"] = enc(a["rank"].astype(np.uint16), "u2")
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats["in_topk"] += int((a["ps_tok"] > 0).sum())
                    stats["gen_tokens"] += it["n"]
                    stats["prompt_len_mismatch"] += int(not it["prompt_ok"])
                fout.flush()
                os.fsync(fout.fileno())
                ntok = sum(len(x["ids"]) for x in b)
                stats["rows"] += len(b)
                stats["tokens"] += ntok
                st_done += ntok
                dt = time.perf_counter() - tb
                el = time.perf_counter() - st_t0
                eta = el / max(st_done, 1) * (st_tok - st_done)
                topk = stats["in_topk"] / max(stats["gen_tokens"], 1)
                log(f"{st} [{stats['rows']}] rows={len(b)} len<={max(len(x['ids']) for x in b)} {dt:.1f}s "
                    f"{ntok / max(dt, 1e-9):,.0f} tok/s | {st}: {st_done:,}/{st_tok:,} tok, ETA {eta / 60:.0f} min | "
                    f"in_topk {100 * topk:.2f}% prompt_len_mismatch {stats['prompt_len_mismatch']}")
    el = time.perf_counter() - t0
    run = {"time_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "argv": sys.argv[1:],
           "shard": args.shard, "model": model_id, "settings": s, "host": platform.node(),
           "torch": torch.__version__, "transformers": __import__("transformers").__version__,
           "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
           "seconds": round(el, 1), "tok_per_s": round(stats["tokens"] / max(el, 1e-9), 1),
           "in_topk_share": stats["in_topk"] / max(stats["gen_tokens"], 1), "stopped": _STOP, **stats}
    with open(out / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(run) + "\n")
    log(f"{'stopped' if _STOP else 'done'}: {stats['rows']} rows, {stats['tokens']:,} tokens in {el / 60:.1f} min "
        f"({run['tok_per_s']:,.0f} tok/s); sampled token in top-k: {100 * run['in_topk_share']:.2f}%")
    if stats["prompt_len_mismatch"]:
        log(f"WARNING: {stats['prompt_len_mismatch']} rows rebuilt a prompt of another length than the run's "
            "prompt_tokens (tokenizer/chat template differs from the run?)")
    return 130 if _STOP else 0


if __name__ == "__main__":
    sys.exit(main())

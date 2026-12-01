"""Everything after generation, from the saved dump alone: CPU only, no model weights, no GPU job.

The dump of a study run (for the main run: the release ``main-run-v1``) holds every generation with its
prompt, the trimmed passages, the scores, the per-token g-values and the watermark keys. With the Qwen3
tokenizer (a few MB, saved next to the dump by ``fetch``) that is enough to redo or extend any analysis:

    python promptset/scripts/from_dump.py fetch                      # -> dump/main (+ dump/main/tokenizer), checked
    python promptset/scripts/from_dump.py check dump/main            # proves the dump reproduces itself
    python promptset/scripts/from_dump.py inventory dump/main        # what is in it, rows and sizes

    # the study's own tables, rebuilt (3 min, ~3 GB RAM; byte-identical to results/main/analysis)
    python promptset/scripts/analyze.py dump/main --out work/analysis

    # z at any token prefix, with or without the repetition mask, other depth weights or fewer keys (seconds)
    python promptset/scripts/from_dump.py rescore dump/main --tokens 100,300,600 --no-mask --out work/nomask.csv

    # new word / token cutoffs or another trimming rule: re-trim, re-score and re-analyse into a derived dump
    python promptset/scripts/from_dump.py recut dump/main --out work/recut600 --words 300,600 --tokens 300,600

    # the anomaly checks of docs/STUDY.md (raw vs trimmed, survivorship, copying, masking)
    python promptset/scripts/from_dump.py diagnose dump/main --out work/diagnose

    # score any new text with the run's keys (e.g. your own edit of a generation)
    python promptset/scripts/from_dump.py score dump/main my_edit.txt

    # after the GPU entropy pass (entropy_pass.py, promptset/job/entropy_job.sh): strength vs model entropy
    python promptset/scripts/from_dump.py entropy dump/main --entropy work/entropy --out work/entropy_analysis

    # one document end to end: prompt, human input, generation(s), every passage with its score
    python promptset/scripts/from_dump.py show dump/main L1_proofread-hindisamay-27f79d7fff-sw-hi

What still needs the GPU (the model): new generations (other prompts, keys, temperatures, models), retrying
the dropped rows, and anything about the model's own probabilities (per-token entropy or log-probs, which the
dump does not store). See promptset/OFFLINE.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import log, md_table, write_jsonl  # noqa: E402
from load_dump import Dump, _read, depth_weights, prefix_z, rate_table, write_csv  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent.parent

RELEASES = {
    # tag: (asset, sha256 of the asset, name of the dump directory inside the archive)
    "main-run-v1": ("dump_main.tar.gz", "39c1b1cd1302f20458578702e20b20f00842696c6f0697723ec21ba774d4be3c", "main"),
}
GITHUB = "https://github.com/Ashutosh1910/indic-watermarking/releases/download"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
TOKENIZER_OPTIONAL = ("vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja")


# --------------------------------------------------------------------------- tokenizer


def tokenizer_spec(dump: Dump | Path | str, given: str | None = None) -> str:
    """The tokenizer to use: ``given``, else ``<dump>/tokenizer`` (written by fetch), else the run's HF id."""
    if given and given.lower() != "auto":
        return given
    path = dump.path if isinstance(dump, Dump) else Path(dump)
    local = path / "tokenizer"
    if (local / "tokenizer.json").exists():
        return str(local)
    man = Dump(path).manifest() if path.is_dir() else {}
    return str(man.get("tokenizer") or man.get("model_id") or "Qwen/Qwen3-14B")


def load_tok(spec: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(spec)


def save_tokenizer(dest: Path, source: str) -> Path:
    """Put the tokenizer files in ``dest``: copied from a local folder, or downloaded from the HF hub."""
    dest.mkdir(parents=True, exist_ok=True)
    src = Path(source)
    if src.is_dir():
        for name in TOKENIZER_FILES + TOKENIZER_OPTIONAL:
            if (src / name).exists():
                shutil.copy2(src / name, dest / name)
    else:
        from huggingface_hub import hf_hub_download
        for name in TOKENIZER_FILES + TOKENIZER_OPTIONAL:
            try:
                p = hf_hub_download(source, name)
            except Exception as e:  # noqa: BLE001
                if name in TOKENIZER_FILES:
                    raise SystemExit(f"could not download {name} of {source} ({e}); pass --tokenizer-from DIR")
                continue
            shutil.copy2(p, dest / name)
    missing = [n for n in TOKENIZER_FILES if not (dest / n).exists()]
    if missing:
        raise SystemExit(f"tokenizer in {dest} lacks {missing}")
    return dest


# --------------------------------------------------------------------------- fetch


def _download(url: str, out: Path) -> None:
    part = out.with_suffix(out.suffix + ".part")
    log(f"downloading {url}")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:   # honours HTTPS_PROXY
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, time.time()
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 10:
                log(f"  {done / 1e6:.0f} / {total / 1e6:.0f} MB")
                last = time.time()
    part.replace(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(dest: Path, tag: str, archive: Path | None, tokenizer_from: str | None, keep: bool) -> Path:
    if tag not in RELEASES:
        raise SystemExit(f"unknown release {tag}; known: {sorted(RELEASES)}")
    asset, want_sha, name = RELEASES[tag]
    dump_dir = dest / name
    dest.mkdir(parents=True, exist_ok=True)
    if (dump_dir / "manifest.json").exists():
        log(f"{dump_dir} already there: not downloading again")
    else:
        arc = archive or dest / asset
        if not arc.exists():
            _download(f"{GITHUB}/{tag}/{asset}", arc)
        got = sha256(arc)
        if got != want_sha:
            raise SystemExit(f"{arc}: sha256 {got} != {want_sha} (partial or wrong file; delete it and retry)")
        log(f"sha256 ok; extracting into {dest}")
        with tarfile.open(arc, "r:gz") as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:  # python < 3.12
                for m in t.getmembers():
                    if m.name.startswith(("/", "..")) or ".." in Path(m.name).parts:
                        raise SystemExit(f"unsafe path in archive: {m.name}")
                t.extractall(dest)
        if archive is None and not keep:
            arc.unlink()
    tok_dir = dump_dir / "tokenizer"
    if not (tok_dir / "tokenizer.json").exists():
        source = tokenizer_from or Dump(dump_dir).manifest().get("tokenizer") or "Qwen/Qwen3-14B"
        log(f"saving the tokenizer ({source}) to {tok_dir}")
        save_tokenizer(tok_dir, source)
    res = check_tokenizer(Dump(dump_dir), str(tok_dir), n=200)
    log(f"tokenizer check: {res['detail']}")
    if not res["ok"]:
        raise SystemExit("the tokenizer does not reproduce the dump's token ids: use the run's own tokenizer")
    log(f"ready: {dump_dir}")
    return dump_dir


# --------------------------------------------------------------------------- inventory / check


def _count(path: Path) -> int:
    return sum(1 for _ in _read(path))


def inventory(dump: Dump) -> list[dict[str, Any]]:
    rows = []
    for sub in ("gen", "trim", "scores", "tokens", "failures", "analysis", "results", "prompts", "config", "logs"):
        d = dump.path / sub
        if not d.is_dir():
            rows.append({"path": sub + "/", "files": 0, "rows": None, "MB": 0, "note": "MISSING"})
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file():
                continue
            n = _count(p) if p.name.endswith((".jsonl", ".jsonl.gz")) else None
            rows.append({"path": str(p.relative_to(dump.path)), "files": 1, "rows": n,
                         "MB": round(p.stat().st_size / 1e6, 2), "note": ""})
    tok = dump.path / "tokenizer"
    rows.append({"path": "tokenizer/", "files": len(list(tok.glob("*"))) if tok.is_dir() else 0, "rows": None,
                 "MB": round(sum(p.stat().st_size for p in tok.glob("*")) / 1e6, 2) if tok.is_dir() else 0,
                 "note": "" if tok.is_dir() else "not saved yet: run fetch, or pass --tokenizer"})
    return rows


def _sample(it: Iterable[dict[str, Any]], n: int, every: int = 1) -> list[dict[str, Any]]:
    out = []
    for i, r in enumerate(it):
        if i % every == 0:
            out.append(r)
        if len(out) >= n:
            break
    return out


def _passage_index(dump: Dump, stream: str, keys: set[tuple]) -> dict[tuple, dict[str, Any]]:
    out = {}
    for r in _read(dump.path / "trim" / f"{stream}.jsonl"):
        k = (str(r["id"]), r.get("attempt"), r.get("cutoff_kind"), r.get("cutoff"))
        if k in keys:
            out[k] = r
    return out


def _tok_key(r: dict[str, Any]) -> tuple:
    return (str(r["id"]), r.get("attempt"), r.get("cutoff_kind"), r.get("cutoff"))


def check_tokenizer(dump: Dump, spec: str, n: int = 100) -> dict[str, Any]:
    """The tokenizer re-tokenises saved passages to exactly the saved token ids."""
    tok = load_tok(spec)
    ok = tot = 0
    for stream in _token_streams(dump):
        recs = _sample(dump.tokens(stream), max(1, n // 4))
        idx = _passage_index(dump, stream, {_tok_key(r) for r in recs})
        for r in recs:
            p = idx.get(_tok_key(r))
            if p is None or not p.get("passage"):
                continue
            tot += 1
            ok += tok(p["passage"], add_special_tokens=False)["input_ids"] == r["token_ids"]
    return {"ok": tot > 0 and ok == tot, "detail": f"{ok}/{tot} passages re-tokenise to the saved ids"}


def _token_streams(dump: Dump) -> list[str]:
    return sorted(p.name[:-len(".jsonl.gz")] for p in (dump.path / "tokens").glob("*.jsonl.gz"))


def check(dump: Dump, tok_spec: str, n: int, trim_ids: int) -> list[dict[str, Any]]:
    """Reproduce samples of every saved stage from the dump alone (CPU)."""
    from _common import add_synthid_to_path
    add_synthid_to_path()
    from synthid_wm import SynthIDVerifier, load_config

    res: list[dict[str, Any]] = []

    def add(name: str, ok: bool, detail: str) -> None:
        res.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
        log(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    need = ["manifest.json", "config/run_config.yaml", "gen", "trim", "scores", "tokens"]
    miss = [x for x in need if not (dump.path / x).exists()]
    add("files", not miss, "all present" if not miss else f"missing {miss}")
    if miss:
        return res
    man = dump.manifest()
    add("run finished", man.get("status") == "done", f"status {man.get('status')}, finished {man.get('finished_utc')}")

    t = check_tokenizer(dump, tok_spec, n)
    add("tokenizer", t["ok"], f"{t['detail']} ({tok_spec})")

    cfg = load_config(str(dump.path / "config" / "run_config.yaml"))
    tok = load_tok(tok_spec)
    v = SynthIDVerifier(cfg.watermark, tok, cfg.detection)
    ok = tot = 0
    for stream in _token_streams(dump):
        for r in _sample(dump.tokens(stream), max(1, n // 20)):
            d = v.token_details(r["token_ids"])
            tot += 1
            ok += d["g_bits"] == r["g_bits"] and d["mask"] == r["mask"]
    add("keys -> g-values", ok == tot and tot > 0,
        f"{ok}/{tot} texts: the saved keys recompute the saved g-values and masks from the token ids")

    # prefix_z of a whole tokens record = the score of that passage
    ok = tot = 0
    for stream in _token_streams(dump):
        recs = {_tok_key(r): r for r in _sample(dump.tokens(stream), max(1, n // 4))}
        p = dump.path / "scores" / f"{stream}.jsonl"
        if not p.exists():
            continue
        for s in _read(p):
            r = recs.pop(_tok_key(s), None)
            if r is None:
                continue
            z, ns = prefix_z(r)
            tot += 1
            ok += ns == s["n_scored"] and abs(z - s["z"]) < 1e-6
            if not recs:
                break
    add("g-values -> scores", ok == tot and tot > 0, f"{ok}/{tot} passages: z from tokens/ equals scores/")

    # re-trim a few generation ids with trim.py: same passages, same acceptance
    for stream in [s for s in ("wm", "ctrl") if (dump.path / "trim" / f"{stream}.jsonl").exists()]:
        ids = _spread_ids(dump, stream, trim_ids)
        if not ids:
            log(f"skip   re-trim {stream}: no scored passages")
            continue
        rows = [g for g in _gen_rows(dump, stream) if str(g["id"]) in ids]
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "gen.jsonl"
            write_jsonl(inp, rows)
            out = Path(td) / "trim.jsonl"
            _run([sys.executable, str(SCRIPTS / "trim.py"), "gen", "--in", str(inp), "--out", str(out),
                  "--tokenizer", tok_spec, *_trim_rule_args(dump)], quiet=True)
            new = {_tok_key(r): r for r in _read(out)}
        old = {_tok_key(r): r for r in _read(dump.path / "trim" / f"{stream}.jsonl") if str(r["id"]) in ids}
        same = sum(1 for k, r in old.items() if k in new and new[k].get("passage") == r.get("passage")
                   and new[k].get("accepted") == r.get("accepted"))
        add(f"re-trim {stream}", same == len(old) == len(new) and len(old) > 0,
            f"{same}/{len(old)} passages of {len(ids)} ids identical (new rows: {len(new)})")

    # human inputs: rebuilt from the repo (pool) and from the generation rows (edit anchors)
    with tempfile.TemporaryDirectory() as td:
        for name in ("pool", "edit_anchors"):
            if not (dump.path / "trim" / f"human.{name}.jsonl").exists():
                continue
            try:
                path = human_inputs(dump, name, Path(td))
            except SystemExit as e:
                add(f"human.{name} input", False, str(e))
                continue
            texts = {str(r["id"]): r["text"] for r in _read(path)}
            old_ids, bad = set(), 0
            for r in _read(dump.path / "trim" / f"human.{name}.jsonl"):
                old_ids.add(str(r["id"]))
                if r.get("accepted") and not texts.get(str(r["id"]), "").startswith(r.get("passage") or ""):
                    bad += 1
            add(f"human.{name} input", not bad and old_ids <= set(texts),
                f"{len(old_ids & set(texts))}/{len(old_ids)} docs rebuilt, {bad} saved passages not a prefix")
    return res


def _run(cmd: list[str], quiet: bool = False, log_path: Path | None = None) -> None:
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(REPO)).returncode
    else:
        code = subprocess.run(cmd, cwd=str(REPO), stdout=subprocess.DEVNULL if quiet else None,
                              stderr=subprocess.DEVNULL if quiet else None).returncode
    if code != 0:
        raise SystemExit(f"failed ({code}): {' '.join(cmd[:4])} ...{f' (log {log_path})' if log_path else ''}")


def _gen_rows(dump: Dump, stream: str) -> Iterator[dict[str, Any]]:
    for p in sorted((dump.path / "gen" / stream).glob("a*.jsonl")):
        if p.name.endswith(".runs.jsonl"):
            continue
        yield from _read(p)


def _spread_ids(dump: Dump, stream: str, n: int) -> set[str]:
    """n ids spread over levels and languages (one id per level x language x view, round robin)."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    seen = set()
    for r in _read(dump.path / "scores" / f"{stream}.jsonl"):
        i = str(r["id"])
        if i not in seen:
            seen.add(i)
            groups[(r.get("level"), r.get("language"), r.get("cutoff_kind"), r.get("k"))].append(i)
    out: set[str] = set()
    j = 0
    while len(out) < n and any(len(g) > j for g in groups.values()):
        for g in groups.values():
            if len(g) > j and len(out) < n:
                out.add(g[j * 7 % len(g)])
        j += 1
    return out


def _study(dump: Dump) -> dict[str, Any]:
    import yaml
    p = dump.path / "config" / "study.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {} if p.exists() else {}


def _trim_rule_args(dump: Dump, min_frac: float | None = None, slack_words: int | None = None) -> list[str]:
    st = _study(dump)
    t = st.get("trim") or {}
    reasons = (st.get("regen") or {}).get("reasons") or ["too_short", "no_sentence_end", "empty"]
    args = ["--regen-reasons", ",".join(reasons)]
    mf = min_frac if min_frac is not None else t.get("min_frac")
    sw = slack_words if slack_words is not None else t.get("slack_words")
    if mf is not None:
        args += ["--min-frac", str(mf)]
    if sw is not None:
        args += ["--slack-words", str(sw)]
    return args


# --------------------------------------------------------------------------- human inputs


ANCHOR_DROP = ("cutoff_kind", "cutoff", "accepted", "reject_reason", "n_words", "n_tokens", "full_units", "min_units",
               "attempt", "attempts_tried", "watermarked", "script_share", "script_ok", "cleaning", "trim_mode",
               "min_frac", "slack", "passage", "stream", "view")


def human_inputs(dump: Dump, name: str, out_dir: Path) -> Path:
    """Rebuild the job's human input file for set ``name`` (not stored in the dump).

    * ``pool``: build_human_pool.py over the corpus folders of the run's study.yaml (in this repo's data/).
    * ``edit_anchors``: the human passages the edit levels were built from, i.e. each generation row's
      ``human_passage`` with the metadata of the saved anchor rows.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"human.{name}.input.jsonl"
    if name == "pool":
        hp = (_study(dump).get("build_inputs") or {}).get("human_pool") or {}
        dirs = hp.get("dirs") or ["hindisamay:hi:data/HindiSamay", "samalochan:hi:data/Samalochan",
                                  "medium:en:data/Medium"]
        for d in dirs:
            folder = Path(d.split(":")[2])
            if not (REPO / folder if not folder.is_absolute() else folder).is_dir():
                raise SystemExit(f"corpus folder {folder} not in this checkout (needed to rebuild human.pool)")
        cmd = [sys.executable, str(SCRIPTS / "build_human_pool.py"), "--out", str(out),
               "--min-words", str(hp.get("min_words", 500))]
        for d in dirs:
            cmd += ["--dir", d]
        _run(cmd, quiet=True)
        return out
    if name == "edit_anchors":
        meta: dict[str, dict[str, Any]] = {}
        for r in _read(dump.path / "trim" / "human.edit_anchors.jsonl"):
            meta.setdefault(str(r["id"]), {k: v for k, v in r.items() if k not in ANCHOR_DROP})
        text: dict[str, str] = {}
        for s in dump.streams():
            for g in _gen_rows(dump, s):
                pid = g.get("passage_id")
                if pid and g.get("human_passage") and str(pid) in meta:
                    text.setdefault(str(pid), g["human_passage"])
        missing = sorted(set(meta) - set(text))
        if missing:
            raise SystemExit(f"{len(missing)} edit anchors have no human_passage in gen/ (e.g. {missing[:2]})")
        write_jsonl(out, ({**m, "id": i, "level": "human", "text": text[i]} for i, m in meta.items()))
        return out
    raise SystemExit(f"unknown human set {name}")


# --------------------------------------------------------------------------- rescore (tokens/ only)


def _weight_tables(depth: int, weights: Sequence[float]):
    """Three lookup tables over 10-bit chunks of g_bits: sum of the weights of the set bits."""
    import numpy as np
    tabs = []
    for c in range(0, depth, 10):
        w = np.zeros(1 << 10)
        for b in range(1 << 10):
            w[b] = sum(weights[c + d] for d in range(10) if c + d < depth and (b >> d) & 1)
        tabs.append(w)
    return tabs


def rescore_records(recs: Iterable[dict[str, Any]], prefixes: Sequence[int] | None, mask: str, method: str | None,
                    depth: int | None, null: str) -> Iterator[dict[str, Any]]:
    """z of token prefixes of each tokens/ record, under detector variants (no model, no keys needed).

    mask: "saved" (the run's repetition mask), "none" (score every position), "only" (only the masked ones).
    method: "weighted_mean" / "mean" (default: as the run). depth: use only the first d keys.
    null: "table" (the run's p0) or "half" (0.5)."""
    import numpy as np
    cache: dict[tuple, Any] = {}
    for r in recs:
        D = int(r["depth"])
        d = int(depth or D)
        m = method or r.get("method", "weighted_mean")
        key = (D, d, m)
        if key not in cache:
            w = depth_weights(d, m) + [0.0] * (D - d)
            cache[key] = (_weight_tables(D, w), sum(x * x for x in w[:d]))
        tabs, w2 = cache[key]
        bits = np.asarray(r["g_bits"], dtype=np.int64)
        keep = np.asarray(r["mask"], dtype=bool)
        if mask == "none":
            keep = np.ones_like(keep)
        elif mask == "only":
            keep = ~keep
        p0 = float(r["null_mean"]) if null == "table" else 0.5
        val = sum(t[(bits >> (10 * i)) & 1023] for i, t in enumerate(tabs)) if len(bits) else np.zeros(0)
        cs = np.cumsum(np.where(keep, val, 0.0))
        cn = np.cumsum(keep)
        ng = int(r["ngram_len"])
        n_tok = len(r["token_ids"])
        base = {k: r.get(k) for k in ("stream", "id", "attempt", "watermarked", "language", "level", "cutoff_kind",
                                       "cutoff")}
        for P in (prefixes or [n_tok]):
            if P > n_tok:
                continue
            n_pos = max(0, P - (ng - 1))
            n = int(cn[n_pos - 1]) if n_pos else 0
            if n:
                score = float(cs[n_pos - 1]) / (d * n)
                z = (score - p0) / math.sqrt(p0 * (1 - p0) * w2 / (d * d * n))
            else:
                score, z = None, 0.0
            yield {**base, "record_tokens": n_tok, "prefix_tokens": P, "n_positions": n_pos, "n_scored": n,
                   "mask_share": 1 - n / n_pos if n_pos else None, "score": score, "z": z,
                   "strength": z / math.sqrt(n) if n else None, "mask_mode": mask, "method": m, "depth": d,
                   "null": null}


def _meta_index(dump: Dump, streams: Sequence[str]) -> dict[tuple, dict[str, Any]]:
    keep = ("pair_id", "genre", "source", "k", "split", "experiment")
    out = {}
    for s in streams:
        p = dump.path / "scores" / f"{s}.jsonl"
        if p.exists():
            for r in _read(p):
                out.setdefault((s, str(r["id"]), r.get("attempt")), {k: r.get(k) for k in keep})
    return out


# --------------------------------------------------------------------------- recut


def recut(dump: Dump, out: Path, words: list[int] | None, tokens: list[int] | None, streams: list[str] | None,
          human: list[str] | None, min_frac: float | None, slack_words: int | None, tok_spec: str, workers: int,
          analysis: bool, analysis_sets: Sequence[str]) -> Path:
    """Re-trim and re-score the saved generations (and the human sets) at new cutoffs / trimming rules into a
    derived dump that load_dump.py and analyze.py read like the original. Generations are not changed:
    texts that do not reach a new cutoff are rejected (there is no regeneration here)."""
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if out.resolve() == dump.path.resolve():
        raise SystemExit("--out must differ from the dump")
    for sub in ("gen", "config", "prompts", "failures", "tokenizer"):   # shared, read-only
        src, dst = dump.path / sub, out / sub
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src.resolve(), target_is_directory=True)
            except OSError:
                shutil.copytree(src, dst)
    man = dump.manifest()
    man.update(recut_of=str(dump.path), recut={"words": words, "tokens": tokens, "min_frac": min_frac,
                                               "slack_words": slack_words})
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    work = out / "work"
    streams = streams or [s for s in dump.streams() if (dump.path / "trim" / f"{s}.jsonl").exists()]
    human = human if human is not None else dump.human_sets()
    run_cfg = str(dump.path / "config" / "run_config.yaml")
    st = _study(dump)
    det = st.get("detection") or {}
    score_args = ["--z-threshold", str(det.get("z_threshold", 3.0)), "--workers", str(workers)]
    if det.get("min_scored") is not None:
        score_args += ["--min-scored", str(det["min_scored"])]
    rule = _trim_rule_args(dump, min_frac, slack_words)

    for s in streams:
        rows = []
        for g in _gen_rows(dump, s):
            c = dict(g.get("cutoffs") or {})
            if words is not None and "words" in c:
                c["words"] = words
            if tokens is not None and "tokens" in c:
                c["tokens"] = tokens
            rows.append({**g, "cutoffs": c})
        inp = work / f"gen.{s}.jsonl"
        write_jsonl(inp, rows)
        log(f"recut: trimming {s} ({len(rows)} generations)")
        _run([sys.executable, str(SCRIPTS / "trim.py"), "gen", "--in", str(inp), "--out", str(out / "trim" / f"{s}.jsonl"),
              "--tokenizer", tok_spec, *rule], log_path=out / "logs" / f"trim.{s}.log")
        inp.unlink()
        log(f"recut: scoring {s}")
        _run([sys.executable, str(SCRIPTS / "verify_generations.py"), "--config", run_cfg, "--tokenizer", tok_spec,
              "--in", str(out / "trim" / f"{s}.jsonl"), "--out", str(out / "scores" / f"{s}.jsonl"), *score_args,
              "--tag", f"stream={s}", "--tag", "view=passage", "--details", str(out / "tokens" / f"{s}.jsonl.gz")],
             log_path=out / "logs" / f"score.{s}.log")
        raw = dump.path / "scores" / f"raw.{s}.jsonl"
        if raw.exists():   # full raw generations do not depend on cutoffs
            shutil.copy2(raw, out / "scores" / raw.name)
    import yaml
    ps = yaml.safe_load((REPO / "promptset" / "config" / "promptset.yaml").read_text(encoding="utf-8"))["cutoffs"]
    hc = st.get("human_cutoffs") or ps
    hw = words if words is not None else hc["words"]
    ht = tokens if tokens is not None else hc["tokens"]
    for name in human:
        log(f"recut: human.{name}")
        src = human_inputs(dump, name, work)
        dst = out / "trim" / f"human.{name}.jsonl"
        _run([sys.executable, str(SCRIPTS / "trim.py"), "human", "--in", str(src), "--out", str(dst),
              "--tokenizer", tok_spec, "--words", *map(str, hw), "--tokens", *map(str, ht), *rule[2:]],
             log_path=out / "logs" / f"human.{name}.log")
        _run([sys.executable, str(SCRIPTS / "verify_generations.py"), "--config", run_cfg, "--tokenizer", tok_spec,
              "--in", str(dst), "--out", str(out / "scores" / f"human.{name}.jsonl"), *score_args,
              "--tag", f"stream=human.{name}", "--tag", "view=passage",
              "--details", str(out / "tokens" / f"human.{name}.jsonl.gz")],
             log_path=out / "logs" / f"score.human.{name}.log")
        src.unlink()
    shutil.rmtree(work, ignore_errors=True)
    import load_dump
    load_dump.report(Dump(out), float(det.get("z_threshold", 3.0)))
    if analysis:
        import analyze
        cfg = analyze.load_config(None, list(analysis_sets))
        analyze.run(out, cfg, tok_spec)
    (out / "RECUT.json").write_text(json.dumps({"source": str(dump.path), "words": words, "tokens": tokens,
                                                "human_cutoffs": {"words": hw, "tokens": ht}, "streams": streams,
                                                "human": human, "min_frac": min_frac, "slack_words": slack_words,
                                                "tokenizer": tok_spec, "seconds": round(time.time() - t0, 1)},
                                               indent=1), encoding="utf-8")
    log(f"recut done in {time.time() - t0:.0f}s: {out} (report.md, results/, analysis/)")
    return out


# --------------------------------------------------------------------------- diagnose


def _mean(v: Iterable[Any]) -> float | None:
    x = [a for a in v if isinstance(a, (int, float)) and math.isfinite(a)]
    return statistics.fmean(x) if x else None


def diagnose(dump: Dump, out: Path, passages_path: Path | None) -> dict[str, list[dict[str, Any]]]:
    """The checks behind docs/STUDY.md "Anomalies we checked", as tables.

    raw_vs_passage: strength of the full raw generation vs its longest scored passage, per cell.
    survivorship:   per cell and cutoff, how many texts reach it, and the strength of the full raw generation
                    (and at the cell's smallest cutoff) of all texts vs of the ones that reach this cutoff:
                    a gap means the long cells hold a selected subset (survivorship).
    copying:        mean f_words / f_ngram of edits by cutoff (long L3/L4 edits copying their input).
    masking:        repetition-mask share by phase, language, view and cutoff (AI vs human).
    dropped:        ids still too short after the last attempt, per stream x language x level."""
    pp = passages_path or dump.path / "analysis" / "passages.jsonl"
    if not pp.exists():
        raise SystemExit(f"{pp} not found: run analyze.py on the dump first")
    rows = list(_read(pp))
    cell = ("stream", "language", "level", "k", "view")
    tables: dict[str, list[dict[str, Any]]] = {}

    # raw vs longest passage
    raw = {(r["stream"], str(r["id"]), r.get("attempt")): r for r in dump.scores("raw")}
    longest: dict[tuple, dict[str, Any]] = {}
    for r in rows:
        if r["phase"] in ("human",):
            continue
        k = (r["stream"], str(r["id"]), r.get("attempt"))
        if k not in longest or (r.get("n_tokens") or 0) > (longest[k].get("n_tokens") or 0):
            longest[k] = r
    agg: dict[tuple, list[tuple]] = defaultdict(list)
    for k, r in longest.items():
        rr = raw.get(k)
        if rr and rr.get("n_scored"):
            agg[tuple(r.get(c) for c in cell)].append((rr["z"] / math.sqrt(rr["n_scored"]), r.get("strength"),
                                                       rr.get("ids_z"), rr["z"]))
    tables["raw_vs_passage"] = [
        {**dict(zip(cell, k)), "n": len(v), "raw_strength": _mean(a for a, *_ in v),
         "passage_strength": _mean(b for _, b, *_ in v),
         "ids_vs_text_z_absdiff": _mean(abs(c - d) for *_, c, d in v if c is not None)}
        for k, v in sorted(agg.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]

    # survivorship
    by_text: dict[tuple, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        if r["phase"] == "human":
            continue
        by_text[tuple(r.get(c) for c in cell) + (str(r["id"]), r.get("attempt"))][r["cutoff"]] = r
    cells: dict[tuple, list[tuple]] = defaultdict(list)
    for k, v in by_text.items():
        rr = raw.get((k[0], k[len(cell)], k[len(cell) + 1]))
        rs = rr["z"] / math.sqrt(rr["n_scored"]) if rr and rr.get("n_scored") else None
        cells[k[:len(cell)]].append((v, rs))
    surv = []
    for c, texts in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        cuts = sorted({x for t, _ in texts for x in t})
        base = cuts[0]
        for cut in cuts:
            reach = [(t, rs) for t, rs in texts if cut in t]
            surv.append({**dict(zip(cell, c)), "cutoff": cut, "n_texts": len(texts), "n_reach": len(reach),
                         "share_reach": len(reach) / len(texts),
                         "strength_here": _mean(t[cut].get("strength") for t, _ in reach),
                         "raw_strength_all": _mean(rs for _, rs in texts),
                         "raw_strength_reach": _mean(rs for _, rs in reach),
                         "base_cutoff": base,
                         "strength_at_base_all": _mean(t[base].get("strength") for t, _ in texts if base in t),
                         "strength_at_base_reach": _mean(t[base].get("strength") for t, _ in reach if base in t)})
    tables["survivorship"] = surv

    # copying by length (edits)
    cp: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["phase"] == "edit":
            cp[(r["language"], r["level"], r["view"], r["cutoff"])].append(r)
    tables["copying"] = [{"language": k[0], "level": k[1], "view": k[2], "cutoff": k[3], "n": len(v),
                          "f_words": _mean(x.get("f_words") for x in v), "f_ngram": _mean(x.get("f_ngram") for x in v),
                          "strength": _mean(x.get("strength") for x in v)}
                         for k, v in sorted(cp.items(), key=lambda kv: tuple(str(x) for x in kv[0][:3]) + (kv[0][3],))]

    # masking
    mk: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("mask_share") is not None:
            mk[(r["phase"], r["language"], r["view"], r["cutoff"])].append(r["mask_share"])
    tables["masking"] = [{"phase": k[0], "language": k[1], "view": k[2], "cutoff": k[3], "n": len(v),
                          "mean_mask_share": _mean(v), "share_over_half": sum(x > 0.5 for x in v) / len(v)}
                         for k, v in sorted(mk.items(), key=lambda kv: tuple(str(x) for x in kv[0][:3]) + (kv[0][3],))]

    # dropped
    dr: dict[tuple, int] = defaultdict(int)
    for r in dump.failures()["dropped"]:
        dr[(r.get("stream"), r.get("language"), r.get("level"), r.get("reason"))] += 1
    tables["dropped"] = [{"stream": k[0], "language": k[1], "level": k[2], "reason": k[3], "n": v}
                         for k, v in sorted(dr.items(), key=lambda kv: tuple(str(x) for x in kv[0]))]

    out.mkdir(parents=True, exist_ok=True)
    md = [f"# Diagnostics: {dump.path.name}", "", diagnose.__doc__.split("\n\n", 1)[1], ""]
    for name, t in tables.items():
        write_csv(out / f"{name}.csv", t)
        md += [f"## {name} ({len(t)} rows, `{name}.csv`)", ""]
        if t:
            cols = list(t[0])
            md += [md_table(cols, [[r[c] for c in cols] for r in t[:400]]), ""]
    (out / "diagnose.md").write_text("\n".join(md), encoding="utf-8")
    return tables


# --------------------------------------------------------------------------- show


def show(dump: Dump, ident: str, as_json: bool) -> dict[str, Any]:
    """Everything the dump has on one generation id (or human doc id / passage_id)."""
    gens = [g for s in dump.streams() for g in ({**x, "stream": s} for x in _gen_rows(dump, s))
            if str(g["id"]) == ident or str(g.get("passage_id")) == ident]
    passages = [p for p in dump.passages(text=True) if str(p["id"]) == ident]
    scores = {(_tok_key(s), s["stream"]): s for s in dump.scores(None) if str(s["id"]) == ident}
    for p in passages:
        s = scores.get((_tok_key(p), p["stream"]))
        if s:
            p.update(z=s["z"], n_scored=s["n_scored"], n_masked=s.get("n_masked"), flag=s.get("flag"),
                     strength=s["z"] / math.sqrt(s["n_scored"]) if s.get("n_scored") else None)
    raw = [s for (k, st), s in scores.items() if s.get("view") == "raw"]
    fails = {k: [r for r in v if str(r.get("id")) == ident] for k, v in dump.failures().items()}
    res = {"id": ident, "generations": gens, "passages": passages, "raw_scores": raw,
           "failures": {k: v for k, v in fails.items() if v}}
    if as_json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return res
    for g in gens:
        print(f"## generation {g['stream']} attempt {g.get('attempt')}: {g.get('language')} {g.get('level')} "
              f"k={g.get('k')} genre={g.get('genre')} finish={g.get('finish_reason')} new_tokens={g.get('n_new_tokens')}")
        for m in g.get("messages") or []:
            c = m["content"]
            print(f"\n[{m['role']}] {c[:1500]}{' ...' if len(c) > 1500 else ''}")
        if g.get("human_passage"):
            print(f"\n[human input, {len(g['human_passage'])} chars] {g['human_passage'][:800]} ...")
        print(f"\n[generation] {g.get('text', '')[:3000]}{' ...' if len(g.get('text', '')) > 3000 else ''}\n")
    if passages:
        print(md_table(["stream", "attempt", "kind", "cutoff", "accepted", "reject", "words", "tokens", "z", "n_scored",
                        "strength", "flag"],
                       [[p["stream"], p.get("attempt"), p.get("cutoff_kind"), p.get("cutoff"), p.get("accepted"),
                         p.get("reject_reason"), p.get("n_words"), p.get("n_tokens"), p.get("z"), p.get("n_scored"),
                         p.get("strength"), p.get("flag")] for p in sorted(
                           passages, key=lambda p: (p["stream"], str(p.get("attempt")), p.get("cutoff_kind") or "",
                                                    p.get("cutoff") or 0))]))
    for r in raw:
        print(f"\nraw generation ({r['stream']} attempt {r.get('attempt')}): z {r['z']:.2f} over {r['n_scored']} "
              f"scored tokens; sampled ids z {r.get('ids_z')}")
    if res["failures"]:
        print("\nfailures:", json.dumps(res["failures"], ensure_ascii=False)[:2000])
    if not (gens or passages):
        print(f"nothing in {dump.path} for id {ident!r}")
    return res


# --------------------------------------------------------------------------- CLI


def _ints(s: str | None) -> list[int] | None:
    return None if s is None else [int(x) for x in s.split(",") if x.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download a release dump, verify it, save the tokenizer next to it")
    f.add_argument("--dest", default="dump", help="folder to extract into (default dump/, gitignored)")
    f.add_argument("--tag", default="main-run-v1")
    f.add_argument("--archive", help="use an already downloaded archive instead of downloading")
    f.add_argument("--tokenizer-from", help="local tokenizer folder or HF id (default: the run's tokenizer from HF)")
    f.add_argument("--keep-archive", action="store_true")

    for name, hlp in (("check", "reproduce samples of every stage from the dump (CPU)"),
                      ("inventory", "list the dump's files with row counts and sizes")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("dump")
        p.add_argument("--tokenizer", default="auto")
        if name == "check":
            p.add_argument("-n", type=int, default=200, help="sample size (passages) per check")
            p.add_argument("--trim-ids", type=int, default=40, help="generation ids to re-trim per stream")
            p.add_argument("--out", help="also write the results as CSV")

    r = sub.add_parser("rescore", help="z at token prefixes from tokens/ under detector variants (no model)")
    r.add_argument("dump")
    r.add_argument("--streams", help="comma list (default: all in tokens/, e.g. wm,ctrl,human.pool)")
    r.add_argument("--tokens", help="token prefixes, e.g. 100,200,400 (default: the whole saved passage)")
    r.add_argument("--mask", choices=["saved", "none", "only"], default="saved")
    r.add_argument("--method", choices=["weighted_mean", "mean"])
    r.add_argument("--depth", type=int, help="use only the first D of the 30 keys")
    r.add_argument("--null", choices=["table", "half"], default="table")
    r.add_argument("--where", action="append", default=[], metavar="KEY=VALUE", help="e.g. language=hi")
    r.add_argument("--out", required=True, help="CSV (one row per text x prefix)")
    r.add_argument("--by", default="stream,language,level,cutoff_kind,prefix_tokens",
                   help="also print a detection / strength table grouped by these columns")
    r.add_argument("--z-threshold", type=float, default=3.0)

    c = sub.add_parser("recut", help="re-trim + re-score + re-analyse at new cutoffs into a derived dump (CPU)")
    c.add_argument("dump")
    c.add_argument("--out", required=True)
    c.add_argument("--words", help="word cutoffs for same_words rows, e.g. 300,600 (default: as saved)")
    c.add_argument("--tokens", help="token cutoffs for same_tokens rows (default: as saved)")
    c.add_argument("--streams", help="comma list (default: every trimmed stream: wm,ctrl)")
    c.add_argument("--human", help="comma list of human sets (default: all; '' = none)")
    c.add_argument("--min-frac", type=float)
    c.add_argument("--slack-words", type=int)
    c.add_argument("--tokenizer", default="auto")
    c.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    c.add_argument("--no-analysis", action="store_true")
    c.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="analysis.yaml override, e.g. primary.cutoff=600")

    d = sub.add_parser("diagnose", help="raw vs trimmed, survivorship, copying, masking, dropped tables")
    d.add_argument("dump")
    d.add_argument("--out", required=True)
    d.add_argument("--passages", help="analysis passages.jsonl (default <dump>/analysis/passages.jsonl)")

    v = sub.add_parser("score", help="score new text(s) with the run's keys (e.g. a hand edit of a generation)")
    v.add_argument("dump")
    v.add_argument("files", nargs="*", help="text files (default: stdin)")
    v.add_argument("--tokenizer", default="auto")

    e = sub.add_parser("entropy", help="join entropy_pass.py output (GPU) to the g-values: strength vs model entropy")
    e.add_argument("dump")
    e.add_argument("--entropy", default="work/entropy", help="entropy_pass.py --out folder")
    e.add_argument("--out", default="work/entropy_analysis")
    e.add_argument("--streams", default="wm,ctrl")
    e.add_argument("--tokenizer", default="auto")
    e.add_argument("--per-token", action="store_true", help="also write tokens.npz (every aligned scored token)")

    s = sub.add_parser("show", help="one id end to end: prompt, input, generation, passages, scores")
    s.add_argument("dump")
    s.add_argument("id")
    s.add_argument("--json", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(Path(a.dest), a.tag, Path(a.archive) if a.archive else None, a.tokenizer_from, a.keep_archive)
        return 0
    dump = Dump(a.dump)
    if a.cmd == "inventory":
        rows = inventory(dump)
        print(md_table(list(rows[0]), [list(r.values()) for r in rows]))
        return 0
    if a.cmd == "check":
        res = check(dump, tokenizer_spec(dump, a.tokenizer), a.n, a.trim_ids)
        print(md_table(["check", "result", "detail"], [list(r.values()) for r in res]))
        if a.out:
            write_csv(Path(a.out), res)
        return 0 if all(r["result"] == "PASS" for r in res) else 1
    if a.cmd == "rescore":
        streams = a.streams.split(",") if a.streams else _token_streams(dump)
        where = [w.partition("=")[::2] for w in a.where]
        meta = _meta_index(dump, streams)

        def recs() -> Iterator[dict[str, Any]]:
            for st in streams:
                for x in dump.tokens(st):
                    x.setdefault("stream", st)
                    if all(str(x.get(k)) == v for k, v in where):
                        yield x
        rows = []
        for x in rescore_records(recs(), _ints(a.tokens), a.mask, a.method, a.depth, a.null):
            x.update(meta.get((x["stream"], str(x["id"]), x.get("attempt")), {}))
            x["flag"] = x["z"] > a.z_threshold
            rows.append(x)
        write_csv(Path(a.out), rows)
        log(f"wrote {a.out} ({len(rows)} rows)")
        by = [k for k in a.by.split(",") if k]
        if rows and by:
            t = rate_table(rows, by)
            st = defaultdict(list)
            for x in rows:
                if x["strength"] is not None:
                    st[tuple(x.get(k) for k in by)].append(x["strength"])
            print(md_table(by + ["n", "detected", "mean z", "mean strength"],
                           [[g[k] for k in by] + [g["n"], f"{g['rate']:.3f}", g["mean_z"],
                                                  _mean(st[tuple(g[k] for k in by)])] for g in t]))
        return 0
    if a.cmd == "recut":
        human = None if a.human is None else [h for h in a.human.split(",") if h]
        recut(dump, Path(a.out), _ints(a.words), _ints(a.tokens), a.streams.split(",") if a.streams else None, human,
              a.min_frac, a.slack_words, tokenizer_spec(dump, a.tokenizer), a.workers, not a.no_analysis, a.set)
        return 0
    if a.cmd == "diagnose":
        t = diagnose(dump, Path(a.out), Path(a.passages) if a.passages else None)
        log(f"wrote {a.out}/diagnose.md and " + ", ".join(f"{k}.csv ({len(v)})" for k, v in t.items()))
        return 0
    if a.cmd == "score":
        from _common import add_synthid_to_path
        add_synthid_to_path()
        from synthid_wm import SynthIDVerifier, load_config
        cfg = load_config(str(dump.path / "config" / "run_config.yaml"))
        ver = SynthIDVerifier(cfg.watermark, load_tok(tokenizer_spec(dump, a.tokenizer)), cfg.detection)
        texts = [(f, Path(f).read_text(encoding="utf-8")) for f in a.files] or [("stdin", sys.stdin.read())]
        out = []
        for name, t in texts:
            r = ver.verify_text(t)
            out.append([name, r.n_tokens, r.n_scored, r.n_masked, round(r.z, 3),
                        round(r.z / math.sqrt(r.n_scored), 4) if r.n_scored else None, r.z > 3.0])
        print(md_table(["text", "tokens", "scored", "masked", "z", "strength", "z > 3"], out))
        return 0
    if a.cmd == "entropy":
        import entropy_analysis
        entropy_analysis.run(dump, Path(a.entropy), Path(a.out), load_tok(tokenizer_spec(dump, a.tokenizer)),
                             a.streams.split(","), a.per_token)
        return 0
    if a.cmd == "show":
        show(dump, a.id, a.json)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU tests of the entropy pass (entropy_pass.py) and its join to the g-values (from_dump.py entropy),
on a tiny random Qwen3 and a small fake dump built from real generate.py output."""

from __future__ import annotations

import gzip
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

import entropy_analysis
import entropy_pass
import generate
from load_dump import Dump, prefix_z
from test_generate_e2e import prompt_rows, write_jsonl


@pytest.fixture(scope="module")
def fake_dump(tiny_model_dir, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("dump")
    prompts = write_jsonl(d / "prompts.jsonl", prompt_rows())
    out = d / "gen" / "wm" / "a0.s0of1.jsonl"
    assert generate.main(["--prompts", str(prompts), "--out", str(out), "--model", str(tiny_model_dir),
                          "--device", "cpu", "--dtype", "float32", "--batch-size", "4"]) == 0
    (d / "config").mkdir()
    shutil.copy(out.with_suffix(".config.yaml"), d / "config" / "run_config.yaml")
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    rng = np.random.default_rng(0)
    recs = []
    rows.sort(key=lambda r: int(r["id"].rsplit("-", 1)[1]))     # prompt order (the file is in batch order)
    for i, r in enumerate(rows):
        ids = list(r["token_ids"])
        if r["finish_reason"] == "eos":
            ids = ids[:-1]
        if i == 1:                               # like C_continue: a human head that is not in the generation
            ids = [5, 6, 7, 8, 9, 10, 11] + ids
        if i == 2:                               # a re-tokenisation difference in the middle
            ids = ids[:20] + [3] + ids[21:]
        n = len(ids)
        recs.append({"id": r["id"], "attempt": 0, "watermarked": True, "language": r["language"],
                     "level": r["level"], "cutoff_kind": "tokens", "cutoff": 40, "token_ids": ids,
                     "g_bits": [int(x) for x in rng.integers(0, 1 << 30, max(0, n - 4))],
                     "mask": [1] * max(0, n - 4), "depth": 30, "ngram_len": 5, "null_mean": 0.4996,
                     "method": "weighted_mean", "stream": "wm", "view": "passage"})
    (d / "tokens").mkdir()
    with gzip.open(d / "tokens" / "wm.jsonl.gz", "wt", encoding="utf-8") as f:
        for x in recs[:-1]:                      # the last generation was not scored: no entropy row for it
            f.write(json.dumps(x) + "\n")
    return d


def run_pass(dump: Path, model: Path, out: Path, *extra: str) -> int:
    return entropy_pass.main(["--dump", str(dump), "--out", str(out), "--model", str(model), "--device", "cpu",
                              "--dtype", "float32", "--streams", "wm", *extra])


@pytest.fixture(scope="module")
def ent_out(fake_dump, tiny_model_dir, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("ent")
    assert run_pass(fake_dump, tiny_model_dir, out, "--token-budget", "2048", "--solo-len", "400") == 0
    return out


def test_rows_and_sanity(fake_dump, ent_out):
    ent = entropy_pass.load_entropy(ent_out)
    gens = {r["id"]: r for r in entropy_pass.gen_rows(fake_dump, "wm")}
    scored = entropy_pass.scored_keys(fake_dump, "wm")
    assert {(k[1], k[2]) for k in ent} == scored and len(scored) == len(gens) - 1
    for k, e in ent.items():
        assert e["n"] == len(gens[k[1]]["token_ids"]) and e["prompt_len_ok"]
        for f in entropy_pass.FIELDS:
            assert len(e[f]) == e["n"]
        assert np.all(e["ent"] >= -1e-3) and np.all((e["p1"] > 0) & (e["p1"] <= 1.001))
        assert np.all(e["coll_s"] <= 1 - 1 / 40 + 1e-2)
        assert np.all(e["lp"] <= 1e-3)
    run = json.loads((ent_out / "runs.jsonl").read_text().splitlines()[-1])
    # the generations were sampled from the top-k: if prompts or positions were off by one, this would drop
    assert run["in_topk_share"] > 0.99, run
    assert run["prompt_len_mismatch"] == 0


def test_batching_does_not_change_results(fake_dump, tiny_model_dir, ent_out, tmp_path):
    assert run_pass(fake_dump, tiny_model_dir, tmp_path, "--max-rows", "1") == 0
    a, b = entropy_pass.load_entropy(ent_out), entropy_pass.load_entropy(tmp_path)
    assert a.keys() == b.keys()
    for k in a:
        for f in ("ent", "lp", "coll_s", "ps_tok"):
            np.testing.assert_allclose(a[k][f], b[k][f], atol=2e-2, rtol=1e-2)


def test_resume_and_shards(fake_dump, tiny_model_dir, ent_out, tmp_path):
    assert run_pass(fake_dump, tiny_model_dir, ent_out) == 0          # nothing to do: no duplicate rows
    lines = (ent_out / "wm.s0of1.jsonl").read_text().splitlines()
    assert len(lines) == len(entropy_pass.load_entropy(ent_out))
    # a killed job: half-written last line, then resume
    shard = tmp_path / "s"
    assert run_pass(fake_dump, tiny_model_dir, shard, "--shard", "0/2") == 0
    p = next(shard.glob("wm.s0of2.jsonl"))
    txt = p.read_text().splitlines(keepends=True)
    p.write_text("".join(txt[:-1]) + txt[-1][: len(txt[-1]) // 2])
    assert run_pass(fake_dump, tiny_model_dir, shard, "--shard", "0/2") == 0
    assert run_pass(fake_dump, tiny_model_dir, shard, "--shard", "1/2") == 0
    got = entropy_pass.load_entropy(shard)
    assert got.keys() == entropy_pass.load_entropy(ent_out).keys()
    assert all(l.endswith("\n") for l in p.read_text().splitlines(keepends=True))


def test_align():
    gen = [1, 2, 3, 4, 5, 6, 7, 8]
    m = entropy_analysis.align(gen, [1, 2, 3])
    assert m.tolist() == [0, 1, 2]
    m = entropy_analysis.align(gen, [9, 9, 3, 4, 5, 6, 7], k=3)
    assert m.tolist() == [-1, -1, 2, 3, 4, 5, 6]
    ok = entropy_analysis.context_ok(m, 3)
    assert ok.tolist() == [False, False, False, False, True, True, True]


def test_analysis_join(fake_dump, ent_out, tiny_model_dir, tmp_path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tiny_model_dir))
    res = entropy_analysis.run(Dump(fake_dump), ent_out, tmp_path, tok, ["wm"], per_token=True)
    texts = {t["id"]: t for t in res["texts"]}
    recs = {r["id"]: r for r in Dump(fake_dump).tokens("wm")}
    assert len(texts) == len(recs)
    for i, rec in recs.items():
        z, n = prefix_z(rec)
        assert texts[i]["strength_all"] == pytest.approx(z / math.sqrt(n), abs=1e-3)
    rows = prompt_rows()
    assert texts[rows[0]["id"]]["coverage"] == 1.0
    assert texts[rows[1]["id"]]["coverage"] < 1.0 and texts[rows[1]["id"]]["n_used"] > 0   # head dropped
    assert texts[rows[2]["id"]]["coverage"] < 1.0                                           # 5 around the swap
    for f in ("summary.md", "texts.csv", "bins.csv", "bins_word.csv", "levels.csv", "decomposition.csv",
              "tokens.npz"):
        assert (tmp_path / f).exists()
    npz = np.load(tmp_path / "tokens.npz")
    assert len(npz["strength"]) == sum(t["n_used"] for t in res["texts"])

"""from_dump.py on a real (tiny, CPU) study dump: check, rescore, recut, diagnose, show, fetch."""

from __future__ import annotations

import hashlib
import json
import math
import tarfile

import pytest

import analyze
import from_dump
import load_dump
from test_run_study import first_run, read_jsonl, setup  # noqa: F401  (module fixtures: one tiny job run)


@pytest.fixture(scope="module")
def dump(first_run):  # noqa: F811
    return load_dump.Dump(first_run["dump"])


def _key(r):
    return (r["stream"], str(r["id"]), r.get("attempt"), r.get("cutoff_kind"), r.get("cutoff"))


def test_check_passes(dump):
    res = from_dump.check(dump, from_dump.tokenizer_spec(dump), n=40, trim_ids=6)
    bad = [r for r in res if r["result"] != "PASS"]
    assert not bad, bad
    names = {r["check"] for r in res}
    assert {"tokenizer", "keys -> g-values", "g-values -> scores", "re-trim wm", "human.pool input",
            "human.edit_anchors input"} <= names


def test_rescore_matches_scores_and_prefix_z(dump):
    recs = []
    for s in ("wm", "human.pool"):
        recs += [{**r, "stream": s} for r in dump.tokens(s)]
    assert recs
    scores = {(r["stream"], str(r["id"]), r.get("attempt"), r.get("cutoff_kind"), r.get("cutoff")): r
              for r in dump.scores("passage")}
    full = list(from_dump.rescore_records(recs, None, "saved", None, None, "table"))
    for row in full:
        s = scores[_key(row)]
        assert row["n_scored"] == s["n_scored"]
        assert row["z"] == pytest.approx(s["z"], abs=1e-9)
    for rec, row in zip(recs, from_dump.rescore_records(recs, [12], "saved", None, None, "table")):
        if row["prefix_tokens"] == 12:
            z, n = load_dump.prefix_z(rec, 12)
            assert (row["n_scored"], row["z"]) == (n, pytest.approx(z, abs=1e-9))
    # no mask: every position scored; "mean" with all keys = the plain mean g-value test
    nm = list(from_dump.rescore_records(recs[:5], None, "none", "mean", None, "half"))
    for rec, row in zip(recs[:5], nm):
        assert row["n_scored"] == len(rec["g_bits"])
        g = sum(bin(b).count("1") for b in rec["g_bits"]) / (rec["depth"] * len(rec["g_bits"]))
        assert row["score"] == pytest.approx(g)
        assert row["z"] == pytest.approx((g - 0.5) / math.sqrt(0.25 / (rec["depth"] * len(rec["g_bits"]))))
    one = next(from_dump.rescore_records(recs[:1], None, "saved", "mean", 1, "table"))
    assert one["depth"] == 1


def test_recut_same_cutoffs_reproduces_the_dump(dump, tmp_path):
    out = from_dump.recut(dump, tmp_path / "same", None, None, None, None, None, None,
                          from_dump.tokenizer_spec(dump), 1, True, [])
    new = load_dump.Dump(out)
    old_s = {(r["stream"], str(r["id"]), r.get("attempt"), r.get("cutoff_kind"), r.get("cutoff")): r
             for r in dump.scores("passage")}
    new_s = {(r["stream"], str(r["id"]), r.get("attempt"), r.get("cutoff_kind"), r.get("cutoff")): r
             for r in new.scores("passage")}
    assert set(old_s) == set(new_s)
    for k, r in old_s.items():
        assert new_s[k]["z"] == pytest.approx(r["z"], abs=1e-9), k
    assert (out / "analysis" / "strength.csv").read_text() == (dump.path / "analysis" / "strength.csv").read_text()
    assert (out / "report.md").exists() and (out / "RECUT.json").exists()
    assert (out / "gen").is_symlink() or (out / "gen").is_dir()


def test_recut_new_cutoffs(dump, tmp_path):
    out = from_dump.recut(dump, tmp_path / "new", [5, 15], None, ["wm"], [], None, None,
                          from_dump.tokenizer_spec(dump), 1, False, [])
    rows = read_jsonl(out / "trim" / "wm.jsonl")
    words = {r["cutoff"] for r in rows if r["cutoff_kind"] == "words"}
    tokens = {r["cutoff"] for r in rows if r["cutoff_kind"] == "tokens"}
    old_tokens = {r["cutoff"] for r in read_jsonl(dump.path / "trim" / "wm.jsonl") if r["cutoff_kind"] == "tokens"}
    assert words <= {5, 15} and words
    assert tokens == old_tokens          # token cutoffs kept as saved
    assert not (out / "trim" / "human.pool.jsonl").exists()
    assert read_jsonl(out / "scores" / "wm.jsonl")


def test_diagnose_and_show(dump, tmp_path, capsys):
    t = from_dump.diagnose(dump, tmp_path / "diag", None)
    assert t["raw_vs_passage"] and t["survivorship"] and t["masking"]
    assert (tmp_path / "diag" / "diagnose.md").exists()
    gid = next(dump.scores("passage"))["id"]
    res = from_dump.show(dump, gid, as_json=False)
    assert res["generations"] and res["passages"]
    assert "generation" in capsys.readouterr().out
    txt = tmp_path / "t.txt"
    txt.write_text(next(g for g in res["generations"])["text"], encoding="utf-8")
    assert from_dump.main(["score", str(dump.path), str(txt)]) == 0
    assert "strength" in capsys.readouterr().out
    assert from_dump.main(["inventory", str(dump.path)]) == 0


def test_fetch_from_archive(dump, tmp_path, monkeypatch):
    arc = tmp_path / "d.tar.gz"
    with tarfile.open(arc, "w:gz") as t:
        t.add(dump.path, arcname="tiny")
    sha = hashlib.sha256(arc.read_bytes()).hexdigest()
    monkeypatch.setitem(from_dump.RELEASES, "test", ("d.tar.gz", sha, "tiny"))
    tok = json.loads((dump.path / "manifest.json").read_text())["tokenizer"]
    d = from_dump.fetch(tmp_path / "x", "test", arc, tok, keep=True)
    assert (d / "tokenizer" / "tokenizer.json").exists()
    assert from_dump.tokenizer_spec(d) == str(d / "tokenizer")
    monkeypatch.setitem(from_dump.RELEASES, "test", ("d.tar.gz", "0" * 64, "tiny"))
    with pytest.raises(SystemExit):
        from_dump.fetch(tmp_path / "y", "test", arc, tok, keep=True)


def test_analyze_default_tokenizer_is_the_dumps(dump):
    assert analyze.resolve_tokenizer(str(dump.path), "auto") == from_dump.tokenizer_spec(dump)
    assert analyze.resolve_tokenizer(str(dump.path), "none") is None

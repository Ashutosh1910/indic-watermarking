"""Join the entropy pass (entropy_pass.py, GPU) to the dump's per-token g-values and ask: does the model's
uncertainty at each step explain how much watermark each token carries, in both languages? (CPU)

    python promptset/scripts/from_dump.py entropy dump/main --entropy work/entropy --out work/entropy_analysis

Per scored token of every wm / ctrl text in ``tokens/`` it takes the per-token strength contribution

    s_i = (sum_d w_d g_{i,d} / D - p0) / sigma,   sigma = sqrt(p0 (1 - p0) sum_d w_d^2) / D

whose mean over a text's scored tokens is exactly that text's strength z / sqrt(n_scored), and pairs it with
the model's sampling distribution at the step that produced the token (``coll_s`` = 1 - sum p^2 under
temperature + top-k, ``ent_s``, ``ent``, ``p1_s``). The passage tokens in ``tokens/`` are the re-tokenised
trimmed text, so they are aligned to the sampled ``token_ids`` first; a scored token is used only when it
and its ngram context (the ngram_len - 1 tokens before it) map to consecutive sampled tokens, i.e. when its
g-value was computed over exactly the tokens the model produced. Human heads of C_continue passages are
in the prompt, not the generation, so they drop out here (they carry no watermark anyway).

Outputs in --out:
    texts.csv          per scored text: strength over all scored tokens and over the aligned ones, mean
                       coll_s / ent_s / ent / p1_s over aligned scored tokens, word-initial share, coverage
    bins.csv           stream x language x coll_s bin: tokens, share, mean strength contribution (+ s.e.)
    bins_word.csv      the same split by word-initial vs word-internal token (the tokenizer hypothesis)
    levels.csv         stream x language x level: mean coll_s, mean entropy, mean strength contribution
    decomposition.csv  per stream, for all levels and for G alone: each language's mean strength, its mean coll_s, a linear fit
                       s = a + b * coll_s per language, and the counterfactual "Hindi tokens with English's
                       coll_s distribution" (bin reweighting), with the share of the en - hi gap it explains
    summary.md         the tables above in one page, with how to read them
    tokens.npz         (--per-token) every aligned scored token: language, stream, level, word_initial,
                       coll_s, ent_s, ent, p1_s, strength contribution, text index into texts.csv
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

COLL_BINS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001)


def align(gen: Sequence[int], pas: Sequence[int], k: int = 6) -> np.ndarray:
    """For each passage token, the index of the same token in the generation (-1 if none).

    Linear time: follow the generation while tokens agree; after a mismatch, re-anchor on the next k-gram
    of the passage that occurs in the generation (first occurrence at or after the last match, else any)."""
    n = len(pas)
    m = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return m
    gen, pas = list(gen), list(pas)
    if gen[:n] == pas:
        m[:] = np.arange(n)
        return m
    index: dict[tuple, list[int]] = defaultdict(list)
    for j in range(len(gen) - k + 1):
        index[tuple(gen[j:j + k])].append(j)
    cur = -1                                   # generation index of the previous passage token, if matched
    last = -1                                  # last matched generation index
    i = 0
    while i < n:
        if cur >= 0 and cur + 1 < len(gen) and gen[cur + 1] == pas[i]:
            cur += 1
        else:
            cur = -1
            hits = index.get(tuple(pas[i:i + k])) if i + k <= n else None
            if hits:
                after = [h for h in hits if h > last]
                cur = after[0] if after else hits[0]
        if cur >= 0:
            m[i] = cur
            last = cur
        i += 1
    return m


def context_ok(m: np.ndarray, ng: int) -> np.ndarray:
    """ok[i]: tokens i-ng+1..i all aligned to consecutive generation positions."""
    ok = m >= 0
    for k in range(1, ng):
        prev = np.full_like(m, -2)
        prev[k:] = m[:-k]
        ok &= prev == m - k
    return ok


def word_initial_table(tok) -> np.ndarray:
    """Byte-level BPE: a token that starts with a space/newline/tab marker (or is a special token) starts
    a word. Everything else continues the previous token's word."""
    vocab = tok.get_vocab()
    size = max(max(vocab.values()) + 1, len(tok))
    t = np.zeros(size, dtype=bool)
    for s, i in vocab.items():
        t[i] = s[:1] in ("Ġ", "Ċ", "ĉ") or (s.startswith("<|") and s.endswith("|>"))
    return t


def _bin(x: np.ndarray) -> np.ndarray:
    return np.clip(np.digitize(x, COLL_BINS) - 1, 0, len(COLL_BINS) - 2)


def _mse(v: np.ndarray) -> tuple[float | None, float | None]:
    if len(v) == 0:
        return None, None
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None


def _r(x: Any, d: int = 4) -> Any:
    return None if x is None else round(float(x), d)


def run(dump, ent_dir: Path, out: Path, tok, streams: Sequence[str] = ("wm", "ctrl"),
        per_token: bool = False) -> dict[str, list[dict[str, Any]]]:
    from _common import log, md_table
    from entropy_pass import load_entropy, gen_rows
    from from_dump import _weight_tables
    from load_dump import depth_weights, write_csv

    out.mkdir(parents=True, exist_ok=True)
    ent = load_entropy(ent_dir, streams)
    log(f"entropy rows: {len(ent)} from {ent_dir}")
    if not ent:
        raise SystemExit(f"no entropy rows in {ent_dir} (run entropy_pass.py first)")
    wi_tab = word_initial_table(tok)

    texts: list[dict[str, Any]] = []
    cols: dict[str, list[np.ndarray]] = defaultdict(list)
    cache: dict[tuple, Any] = {}
    for st in streams:
        gids = {}
        for r in gen_rows(dump.path, st):
            k = (st, str(r["id"]), int(r.get("attempt") or 0))
            if k in ent:
                gids[k] = np.asarray(r["token_ids"], dtype=np.int64)
        n_rec = n_missing = 0
        for rec in dump.tokens(st):
            k = (st, str(rec["id"]), int(rec.get("attempt") or 0))
            n_rec += 1
            e = ent.get(k)
            if e is None or k not in gids:
                n_missing += 1
                continue
            D, ng, p0 = int(rec["depth"]), int(rec["ngram_len"]), float(rec["null_mean"])
            meth = rec.get("method", "weighted_mean")
            if (D, meth) not in cache:
                w = depth_weights(D, meth)
                cache[(D, meth)] = (_weight_tables(D, w), sum(x * x for x in w))
            tabs, w2 = cache[(D, meth)]
            sigma = math.sqrt(p0 * (1 - p0) * w2) / D
            bits = np.asarray(rec["g_bits"], dtype=np.int64)
            keep = np.asarray(rec["mask"], dtype=bool)
            val = sum(t[(bits >> (10 * i)) & 1023] for i, t in enumerate(tabs)) if len(bits) else np.zeros(0)
            s_pos = (val / D - p0) / sigma                       # per g position (token index j + ng - 1)
            pas = np.asarray(rec["token_ids"], dtype=np.int64)
            m = align(gids[k], pas)
            ok = context_ok(m, ng)[ng - 1:ng - 1 + len(bits)]
            gi = m[ng - 1:ng - 1 + len(bits)]
            use = keep & ok & (gi < e["n"])
            g_idx = gi[use]
            tok_ids = pas[ng - 1:ng - 1 + len(bits)][use]
            wi = wi_tab[np.clip(tok_ids, 0, len(wi_tab) - 1)]
            s_use = s_pos[use]
            row = {"stream": st, "id": rec["id"], "attempt": k[2], "language": rec.get("language"),
                   "level": rec.get("level"), "cutoff_kind": rec.get("cutoff_kind"), "cutoff": rec.get("cutoff"),
                   "n_tokens": len(pas), "n_scored": int(keep.sum()), "n_used": int(use.sum()),
                   "coverage": _r(use.sum() / max(keep.sum(), 1)),
                   "strength_all": _r(s_pos[keep].mean()) if keep.any() else None,
                   "strength_used": _r(s_use.mean()) if len(s_use) else None}
            for f in ("coll_s", "ent_s", "ent", "p1_s"):
                row[f"mean_{f}"] = _r(e[f][g_idx].mean()) if len(g_idx) else None
            row["word_initial_share"] = _r(wi.mean()) if len(wi) else None
            row["in_topk_share"] = _r((e["ps_tok"][g_idx] > 0).mean()) if len(g_idx) else None
            ti = len(texts)
            texts.append(row)
            if len(g_idx):
                cols["text"].append(np.full(len(g_idx), ti, dtype=np.int32))
                cols["s"].append(s_use.astype(np.float32))
                cols["wi"].append(wi)
                for f in ("coll_s", "ent_s", "ent", "p1_s"):
                    cols[f].append(e[f][g_idx].astype(np.float32))
        log(f"{st}: {n_rec} scored texts, {n_missing} without an entropy row")

    T = {k: np.concatenate(v) for k, v in cols.items()}
    tlang = np.array([t["language"] or "" for t in texts])
    tstream = np.array([t["stream"] for t in texts])
    tlevel = np.array([t["level"] or "" for t in texts])
    lang, stream, level = tlang[T["text"]], tstream[T["text"]], tlevel[T["text"]]
    b = _bin(T["coll_s"])

    bins, bins_word, levels, decomp = [], [], [], []
    for st in streams:
        for lg in ("en", "hi"):
            sel = (stream == st) & (lang == lg)
            n_all = int(sel.sum())
            for bi in range(len(COLL_BINS) - 1):
                x = sel & (b == bi)
                mu, se = _mse(T["s"][x])
                bins.append({"stream": st, "language": lg, "coll_lo": COLL_BINS[bi], "coll_hi": min(COLL_BINS[bi + 1], 1.0),
                             "tokens": int(x.sum()), "share": _r(x.sum() / max(n_all, 1)),
                             "mean_coll_s": _r(T["coll_s"][x].mean()) if x.any() else None,
                             "mean_ent_s": _r(T["ent_s"][x].mean()) if x.any() else None,
                             "strength": _r(mu), "se": _r(se)})
                for wv, wn in ((True, "word_initial"), (False, "word_internal")):
                    y = x & (T["wi"] == wv)
                    mu2, se2 = _mse(T["s"][y])
                    bins_word.append({"stream": st, "language": lg, "piece": wn, "coll_lo": COLL_BINS[bi],
                                      "coll_hi": min(COLL_BINS[bi + 1], 1.0), "tokens": int(y.sum()),
                                      "share_of_language": _r(y.sum() / max(n_all, 1)),
                                      "strength": _r(mu2), "se": _r(se2)})
            for lv in sorted(set(level[sel])):
                x = sel & (level == lv)
                mu, se = _mse(T["s"][x])
                levels.append({"stream": st, "language": lg, "level": lv, "texts": int(((tstream == st) & (tlang == lg) & (tlevel == lv)).sum()),
                               "tokens": int(x.sum()), "mean_coll_s": _r(T["coll_s"][x].mean()),
                               "mean_ent_s": _r(T["ent_s"][x].mean()), "mean_ent": _r(T["ent"][x].mean()),
                               "word_initial_share": _r(T["wi"][x].mean()), "strength": _r(mu), "se": _r(se)})
        # decomposition: per-bin strength of one language with the other's bin shares. Scopes: every level,
        # and level G alone (the headline cell; levels differ in mix between the languages).
        for scope in ("all", "G"):
            per = {}
            for lg in ("en", "hi"):
                sel = (stream == st) & (lang == lg)
                if scope == "G":
                    sel = sel & (level == "G")
                if not sel.any():
                    continue
                sh = np.array([((b == bi) & sel).sum() for bi in range(len(COLL_BINS) - 1)], dtype=float) / sel.sum()
                mu = np.array([T["s"][(b == bi) & sel].mean() if ((b == bi) & sel).any() else np.nan
                               for bi in range(len(COLL_BINS) - 1)])
                c = T["coll_s"][sel]
                A = np.vstack([np.ones_like(c), c]).T
                coef, *_ = np.linalg.lstsq(A.astype(np.float64), T["s"][sel].astype(np.float64), rcond=None)
                wsel = sel & T["wi"]
                per[lg] = {"share": sh, "mu": mu, "mean": float(T["s"][sel].mean()), "coll": float(c.mean()),
                           "a": float(coef[0]), "b": float(coef[1]), "tokens": int(sel.sum()),
                           "wi_share": float(T["wi"][sel].mean()),
                           "s_wi": float(T["s"][wsel].mean()) if wsel.any() else None,
                           "s_wint": float(T["s"][sel & ~T["wi"]].mean()) if (sel & ~T["wi"]).any() else None,
                           "coll_wi": float(T["coll_s"][wsel].mean()) if wsel.any() else None,
                           "coll_wint": float(T["coll_s"][sel & ~T["wi"]].mean()) if (sel & ~T["wi"]).any() else None}
            for lg, p in per.items():
                row = {"stream": st, "scope": scope, "language": lg, "tokens": p["tokens"], "strength": _r(p["mean"]),
                       "mean_coll_s": _r(p["coll"]), "fit_a": _r(p["a"]), "fit_b": _r(p["b"]),
                       "word_initial_share": _r(p["wi_share"]), "strength_word_initial": _r(p["s_wi"]),
                       "strength_word_internal": _r(p["s_wint"]), "coll_s_word_initial": _r(p["coll_wi"]),
                       "coll_s_word_internal": _r(p["coll_wint"])}
                other = "en" if lg == "hi" else "hi"
                if other in per:
                    o = per[other]
                    ok = ~np.isnan(p["mu"])
                    cf = float(np.nansum(o["share"][ok] * p["mu"][ok]) / max(o["share"][ok].sum(), 1e-12))
                    row["strength_with_other_coll_mix"] = _r(cf)
                    row["strength_fit_at_other_mean_coll"] = _r(p["a"] + p["b"] * o["coll"])
                    gap = per["en"]["mean"] - per["hi"]["mean"]
                    if lg == "hi" and abs(gap) > 1e-9:
                        row["gap_en_minus_hi"] = _r(gap)
                        row["gap_share_explained_by_coll_mix"] = _r((cf - p["mean"]) / gap, 3)
                decomp.append(row)

    write_csv(out / "texts.csv", texts)
    write_csv(out / "bins.csv", bins)
    write_csv(out / "bins_word.csv", bins_word)
    write_csv(out / "levels.csv", levels)
    write_csv(out / "decomposition.csv", decomp)
    if per_token:
        codes = {lv: i for i, lv in enumerate(sorted(set(tlevel)))}
        np.savez_compressed(out / "tokens.npz", language_hi=(lang == "hi"), stream_wm=(stream == "wm"),
                            level=np.array([codes[x] for x in level], dtype=np.int16),
                            level_names=np.array(list(codes)), word_initial=T["wi"], coll_s=T["coll_s"],
                            ent_s=T["ent_s"], ent=T["ent"], p1_s=T["p1_s"], strength=T["s"], text=T["text"])

    def tbl(rows, keys):
        return md_table(keys, [[r.get(k) for k in keys] for r in rows]) if rows else "(none)"
    cov = defaultdict(list)
    for t in texts:
        if t["n_scored"]:
            cov[(t["stream"], t["language"])].append(t["n_used"] / t["n_scored"])
    md = ["# Entropy vs watermark strength", "",
          f"Dump `{dump.path}`, entropy `{ent_dir}`. Strength contribution s of a token = its weighted g-score "
          "minus p0, in units of the per-token null s.d.; the mean of s over a text's scored tokens is that text's "
          "z / sqrt(n_scored). Only scored tokens whose ngram context maps onto the sampled tokens are used.", "",
          "Coverage (aligned scored / scored tokens, mean over texts): " +
          ", ".join(f"{s}/{l} {np.mean(v):.3f}" for (s, l), v in sorted(cov.items())), "",
          "## Decomposition", "",
          "If the language gap comes from how uncertain the model is, `strength_with_other_coll_mix` for Hindi "
          "(Hindi's own per-bin strength, English's mix of coll_s) should move most of the way to English's "
          "strength, and the per-bin strengths in bins.csv should overlap across languages. `ctrl` (no watermark) "
          "should be about 0 in every bin.", "",
          tbl(decomp, ["stream", "scope", "language", "tokens", "strength", "mean_coll_s", "fit_a", "fit_b",
                       "strength_with_other_coll_mix", "gap_share_explained_by_coll_mix",
                       "word_initial_share", "strength_word_initial", "strength_word_internal",
                       "coll_s_word_initial", "coll_s_word_internal"]), "",
          "## Strength by coll_s bin (wm)", "",
          tbl([r for r in bins if r["stream"] == "wm"],
              ["language", "coll_lo", "coll_hi", "tokens", "share", "mean_ent_s", "strength", "se"]), "",
          "## By level (wm)", "",
          tbl([r for r in levels if r["stream"] == "wm"],
              ["language", "level", "texts", "tokens", "mean_coll_s", "mean_ent_s", "word_initial_share",
               "strength", "se"]), ""]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    log(f"wrote {out}/summary.md, texts.csv ({len(texts)}), bins.csv, bins_word.csv, levels.csv, decomposition.csv")
    return {"texts": texts, "bins": bins, "bins_word": bins_word, "levels": levels, "decomposition": decomp}

# Analysing a study from its dump (no GPU, no re-run)

The main run's dump (release [`main-run-v1`](https://github.com/Ashutosh1910/indic-watermarking/releases/tag/main-run-v1))
holds everything the GPU job produced: every generation with its prompt and token ids, every trimmed passage
(accepted and rejected), every score, the per-token g-values and repetition mask of every scored text, the
watermark keys, the failures and the logs. With the Qwen3 tokenizer (saved next to the dump by `fetch`) that is
enough to redo or extend any analysis on a laptop. **Nothing below loads the model or needs a GPU.**

Tool: `promptset/scripts/from_dump.py`. Needs `pip install -r promptset/requirements.txt` (torch CPU is fine).

## Start

```bash
python promptset/scripts/from_dump.py fetch             # download 433 MB, check sha256, unpack to dump/main (1.9 GB),
                                                        # save the tokenizer to dump/main/tokenizer and check it
python promptset/scripts/from_dump.py check dump/main   # about 1 min: proves the dump reproduces itself (below)
```

`fetch` downloads the tokenizer from the Hugging Face hub (`Qwen/Qwen3-14B`, tokenizer files only). Offline or
behind a block, give a local copy: `--tokenizer-from DIR` (any Qwen3 tokenizer folder; `check` verifies it gives
the run's exact ids). Already downloaded the archive? `--archive dump_main.tar.gz`. Every tool below uses
`dump/main/tokenizer` automatically (`analyze.py` too); `--tokenizer` overrides it.

`check` re-derives samples of every stage from the dump and fails loudly if anything does not match:

| check | what it proves |
|---|---|
| tokenizer | saved passages re-tokenise to exactly the saved token ids |
| keys -> g-values | the saved keys recompute the saved g-values and masks (so any text can be scored with them) |
| g-values -> scores | z recomputed from `tokens/` equals `scores/` |
| re-trim wm / ctrl | `trim.py` on the saved generations gives the saved passages and acceptance, byte for byte |
| human inputs | the human pool (from `data/` in this repo) and the edit anchors (from the generation rows) rebuild exactly |

On the main run every check passes, and `analyze.py dump/main --out work/analysis` rebuilds
`results/main/analysis/` byte-identically in about 3 minutes (about 3 GB of RAM).

## Which tool for which question

| I want to... | command (all CPU) | time on a laptop |
|---|---|---|
| the study's tables with other settings (bootstrap, primary cell, f bins, threshold) | `analyze.py dump/main --out work/a --set primary.cutoff=800` | 3 min |
| per-doc text next to its scores | `from_dump.py show dump/main <id>`, or `Dump("dump/main").results_df(text=True)` | seconds |
| z at **other token lengths** | `from_dump.py rescore dump/main --tokens 100,300,600 --out x.csv` | under 1 min |
| the effect of the **repetition mask** | `rescore ... --mask none` (score every position) or `--mask only` | under 1 min |
| other detector settings: plain mean, fewer keys, p0 = 0.5 | `rescore ... --method mean`, `--depth 10`, `--null half` | under 1 min |
| per-token g-values and masks of a text | `Dump(...).tokens("wm")`, `load_dump.g_matrix(rec)`, `prefix_z(rec, n)` | seconds |
| **other word or token cutoffs**, or another trimming rule (min_frac, slack) | `from_dump.py recut dump/main --out work/r --words 300,600 --tokens 300,600` | see below |
| the Hindi anomaly checks (raw vs trimmed, survivorship, copying, masking, dropped) | `from_dump.py diagnose dump/main --out work/diag` | seconds |
| equal-f fits, f per passage | `analysis/f_fit.csv`, `analysis/passages.jsonl` (`f_words`, `f_ngram`); refit with `analyze.py` | 3 min |
| FPR by any breakdown (genre, source, length) | `load_dump.py rates dump/main --by stream,language,genre,cutoff --where watermarked=human` | 1 min |
| FPR at another threshold | `load_dump.py rates ... --z-threshold 4`, or `rescore` output's `z` | 1 min |
| dropped and rejected rows | `failures/dropped.*.jsonl`; every rejection with its reason in `trim/*.jsonl` (`accepted`, `reject_reason`) | seconds |
| score any new text (e.g. a hand edit of a generation) with the run's keys | `from_dump.py score dump/main my_edit.txt` (or stdin) | seconds |
| what is in the dump | `from_dump.py inventory dump/main`; layout in `JOB.md` ("Dump layout") | seconds |

### `rescore`: from the saved g-values

Works on `tokens/<stream>.jsonl.gz`: for each scored text (the longest accepted passage of each generation
attempt and human doc; shorter cutoffs are its prefixes) it recomputes z at the token prefixes you ask for, under
detector variants. It needs neither the keys nor the tokenizer, because the g-values of all 30 keys are saved for
every position. One CSV row per text x prefix (`z`, `n_scored`, `mask_share`, `strength`, plus `pair_id`,
`genre`, ...); `--by` prints a detection and strength table. `--where language=hi` filters.

A prefix of N tokens is the first N tokens of the longest passage, not a passage cut at a sentence end: for
"same as the study" passages at a new length use `recut`.

### `recut`: new cutoffs, same pipeline

Re-runs the CPU stages of the job (trim.py, verify_generations.py for the AI streams and both human sets,
`load_dump.py report`, `analyze.py`) on the saved generations with new cutoffs or trimming rules, into a derived
dump folder that every tool reads like the original. `gen/`, `config/` and `failures/` are linked, not copied.

* `--words` replaces the word cutoffs of rows that had word cutoffs, `--tokens` the token cutoffs; the other kind
  stays as saved. The human sets get the same lists (defaults: `promptset.yaml`).
* `--min-frac`, `--slack-words` change the acceptance rule. `--streams wm`, `--human pool` narrow the work.
* Generations are never changed: a text that does not reach a new, longer cutoff is rejected (there is no
  regeneration without the GPU). Edit inputs were cut at 1,200 words / 1,500 tokens, so longer edit cutoffs
  cannot be studied from this run.
* With the same cutoffs it reproduces the dump's scores exactly (tested).
* Time: the job's own trim and score stages took about 25 min with 8 CPU workers; plan for about an hour on a
  4-core laptop for everything, less with `--streams` / `--human`. Peak RAM about 3 GB.

### `diagnose`

Tables behind `docs/STUDY.md` "Anomalies we checked", from `analysis/passages.jsonl` and the raw scores:

* `raw_vs_passage.csv`: strength of each full raw generation vs its longest scored passage, per cell, and how far
  the sampled-ids z is from the text z.
* `survivorship.csv`: per cell and cutoff, how many texts reach it, and the raw-generation strength of all texts
  vs those that reach it. Example: Hindi C_continue k50 at 1,200 words keeps 72 of 601 texts, whose raw
  strength is 0.036 against 0.151 for all.
* `copying.csv`: f_words and f_ngram of L1-L4 by cutoff. `masking.csv`: mask share by phase, language, view,
  cutoff. `dropped.csv`: dropped ids per stream x language x level.

Run it on a `recut` folder too (after its analysis).

## What still needs the GPU

Only things that need the model itself:

* **New generations**: other prompts, levels, temperatures, top-k, keys, ngram length, models, or more samples.
  Run the job (`JOB.md`) with fresh keys and a new dump name.
* **Retrying dropped rows** or reaching longer cutoffs than the generations reached.
* **The model's own probabilities**: per-token entropy, log-probs or the top-k candidates at each step are not in
  the dump. They would explain *why* Hindi carries less watermark per token (tournament sampling can only move
  probability where the model is uncertain). Getting them needs a forward pass of Qwen3-14B over the saved token
  ids (`gen/*/*.jsonl`, `token_ids` with the prompt from `messages`): no sampling, much cheaper than the run, but
  still a GPU job. It is ready to run: `entropy_pass.py` + `job/entropy_job.sh` (about 1-1.5 h on 2 H200), and its
  output is joined to the g-values on CPU by `from_dump.py entropy` (guide: [ENTROPY.md](ENTROPY.md)).
* **A trained (Bayesian) detector**: training itself can run on CPU from `tokens/` g-values, but it is not
  implemented here (see `synthid/synthid_wm/verify.py`).

Everything else (other cutoffs, views, thresholds, masks, depth weights, f, fits, FPR breakdowns, per-doc
inspection, the anomaly checks) runs from the dump.

## Rules that still apply

* The dump contains corpus text (non-commercial research only) and the main run's watermark keys, which are
  public since the release: never reuse them for a new run. Keep `dump/` and `work/` out of git (gitignored).
* Do not hand-edit `results/`; regenerate from the dump. A derived (`recut`) dump is a new result: name its
  settings when you report from it.

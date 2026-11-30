# The study: SynthID-Text watermark strength in Hindi vs English

This is the one-file account of the study (the reasons behind each choice are in [`DECISIONS.md`](DECISIONS.md)): the question, the data, how texts were made and cut to length,
what was measured, how the main run was done, and what it found. Every number here comes from a file in
[`results/main/`](../results/main/) and names it, so you can check it. Details of each step live in the
`promptset/` docs linked from each section.

## Question

How strong is a SynthID-Text watermark in Hindi compared with English, and how does that change with

* **how much of the text the model wrote** (from generating everything to only proofreading a human text), and
* **how long the text is**, counted in words and, separately, in tokens?

Hindi is expensive in tokens. Qwen3 uses **4.57 tokens per Hindi word vs 1.26 per English word**
(`promptset/config/promptset.yaml`, `tokens_per_word`). So "the same length" means two different things, and
the study measures both.

## Setup at a glance

| | |
|---|---|
| Model | `Qwen/Qwen3-14B`, bfloat16, thinking off, `temperature 0.7, top_k 40, top_p 1.0` |
| Watermark | SynthID-Text (transformers), 30 keys, `ngram_len 5`, applied over the top-k candidates (PR #16) |
| Detector | weighted-mean score, z statistic, flag iff **z > 3** with at least 50 scored tokens |
| Languages | Hindi (`hi`), English (`en`) |
| Run | Sharanga HPC, 2 x H200, Slurm job 476015, 2026-11-29, code at `16b97b3` (`results/main/manifest.json`) |

## Human corpora

Human text plays two roles: it is the input that the edit levels rewrite, and it is the null set for the
false-positive check (same keys, same trimming).

| language | corpus | documents | used for |
|---|---|---|---|
| hi | HindiSamay (hindisamay.com) | 1,696 (story 1,035 / essay 661) | edit inputs + FPR pool |
| hi | Samalochan (samalochan.com) | 576 (mostly essays) | edit inputs + FPR pool |
| en | Medium, filtered (fabiochiu/medium-articles) | 3,992 (story 1,143 / essay 2,849) | edit inputs + FPR pool |

The English set is literary prose filtered to before 2022 (no LLM-era text) and over 500 words. The FPR pool
takes every document of at least 500 words (`study.yaml`, `build_inputs.human_pool`). The texts are under
`data/` (copyright stays with the authors: non-commercial research only, do not redistribute). See [`promptset/EDIT_LEVELS.md`](../promptset/EDIT_LEVELS.md), "Study corpora".

## Prompts and levels

**No prompt was written or translated by Claude.** Every task text is a human-written prompt from an existing
dataset, and every translation is machine-only (IndicTrans2 1B, used exactly as produced, reviewed only to
flag or drop).

* **English prompts**: WritingPrompts (story premises), PERSUADE 2.0 (essay prompts), plus human writing
  requests from WildChat-1M, No Robots, Dolly 15k and oasst2.
* **Hindi prompts**: Aya and Anudesh human-written Hindi requests, filtered.
* **Pairs**: every prompt is used in both languages (its native language plus the IndicTrans2 translation).
  473 pairs (946 rows) after review and dedup, over story / opinion / essay / personal
  (`promptset/data/G_prompts.jsonl`, PR #9). Sources, licenses and the selection rules:
  [`promptset/README.md`](../promptset/README.md).

The **levels** grade how much of the final text the model wrote:

| level | what the model does | share the model wrote |
|---|---|---|
| `G` | writes from a prompt in the prompt set | 100 % |
| `G_title` | writes from the title of a human document | 100 % |
| `O_outline` | writes from an outline the model first extracted (unwatermarked, `OX`) from a human document | 100 % |
| `C_continue` k = 25 / 50 / 75 | continues a human text given its first k % | about 100 - k % |
| `L4_rewrite` | rewrites a human text | most |
| `L3_paraphrase` | paraphrases it | some |
| `L2_polish` | polishes it | little |
| `L1_proofread` | proofreads it | almost none |

Edit-level inputs are human passages from the corpora above, 300 documents per language with a 50/50
story/essay mix. In the main run L1-L4 and C used 200 of them per language (`study.yaml`, `edit_subsample`);
G_title, OX/O and the human anchors used all 300. Prompt wording comes from fixed kit templates
(`promptset/config/ai_levels_prompts.json`). Details: [`promptset/EDIT_LEVELS.md`](../promptset/EDIT_LEVELS.md).

## Length control

Two views of length, both cut from the **same generations**:

* **same words**: cutoffs 100, 200, 400, 800, 1,200 words;
* **same tokens**: cutoffs 200, 400, 800, 1,500 Qwen3 tokens.

The rule, the same for AI and human text:

1. Generate to about **1.3 x N** (the row's `max_new_tokens`).
2. **Cut at the last sentence end** (`. ! ? । ॥`, plus closing quotes) at or before N.
3. **Accept** iff the cut keeps n >= min(0.95 N, N - slack). The slack is 30 words, or 30 words' worth of
   tokens (en 38, hi 137), so the passage lands within about 5 % of N.
4. Rows whose largest cutoff fails for length are **regenerated with a new seed**, at most 2 attempts in all
   (`study.yaml`, `regen.max_attempts: 1` extra). Per cutoff the first accepted attempt is used.

Human passages are trimmed with the same rule, and edit inputs are cut to length before the model sees them.
Use each passage's actual `n_words` / `n_tokens`, not just N: at small Hindi token cutoffs a passage can be
well under N.

## Metrics

* **Per-token strength = z / sqrt(n_scored).** For watermarked text z grows like sqrt(n), so strength is the
  signal per scored token, independent of length. Compare languages by strength, not by z: at equal words
  Hindi has about 4.5 x the tokens, which raises z by about 2 x on its own.
* **Detection rate** = share of passages with z > 3.
* **f** = share of the passage the model actually wrote (`f_words`, `f_tokens`, `f_ngram`; alignment against
  the human input). Compare edit levels **at equal f**, not by level name.
* **Repetition masking**: the detector skips positions whose n-gram context repeats; `mask_share` is the
  skipped share. It is much higher in Hindi (below).
* **CIs**: 95 % cluster bootstrap over `pair_id` (one document or one prompt pair), because cutoffs of one
  text are nested prefixes and levels share documents.
* **Primary comparison** (fixed before the run): Hindi minus English strength, same-tokens view, 400 tokens.

Definitions and every output table: [`promptset/ANALYSIS.md`](../promptset/ANALYSIS.md).

## How it was run

1. **Pilot** (`dump/pilot`, `filters=[split=pilot]`): every level in both languages on 8 documents per
   language plus the pilot G prompts. It checked the pipeline and measured throughput.
2. **Main** (`dump/main`, `filters=[split=pilot,main]`): the full run, pilot rows included so it stands alone.

Both on Sharanga with one command each, `bash promptset/job/submit.sh --dump dump/<name> ...` (2 x H200,
23 h 50 min jobs that requeue themselves and resume). Progress was followed in `dump/<name>/status.txt`.
PR #18 lowered host memory (80 GB per GPU, streamed scoring) so the main run's scoring fit. The main run
finished in one job, 2026-11-29 02:09 to 19:44 UTC, about 17.5 h from generation to analysis
(`dump/main/job_runs.jsonl`).
How to run it yourself: [`promptset/JOB.md`](../promptset/JOB.md). Why each step is the way it is (Sharanga
settings, speedups, retries, pilots, the out-of-memory fix): [`DECISIONS.md`](DECISIONS.md).

## Main-run results

**Completeness.** No selected row is missing (`failures/missing.*.txt` are empty). After the retry, 4,849
watermarked and 314 control ids still had their **largest** cutoff rejected for length (`dropped.*.jsonl`);
their smaller cutoffs are still used. The retry recovered 551 of 5,400 watermarked ids (10 %) and 83 of 397
control ids (21 %) at the largest cutoff. Most drops are C_continue (1,733), O_outline (1,087) and G_title
(794) rows in both languages, where the model ended before the longest cutoff.

### Headline: Hindi carries about half the per-token signal

Strength and detection at 400, from `results/main/analysis/strength.csv` (stream `wm`). Columns: strength,
detection rate, n passages, mean f_words.

**Same tokens (400 tokens)**

| level | hi strength | hi det. | hi n | hi f | en strength | en det. | en n | en f |
|---|---|---|---|---|---|---|---|---|
| G | 0.150 | 32% | 355 | 1.00 | 0.278 | 92% | 359 | 1.00 |
| G_title | 0.147 | 31% | 498 | 1.00 | 0.291 | 96% | 503 | 1.00 |
| O_outline | 0.082 | 13% | 557 | 1.00 | 0.299 | 98% | 525 | 1.00 |
| C_continue k25 | -0.004 | 0% | 558 | 0.03 | 0.110 | 38% | 543 | 0.35 |
| C_continue k50 | -0.007 | 0% | 558 | 0.00 | 0.022 | 4% | 535 | 0.10 |
| C_continue k75 | -0.007 | 0% | 558 | 0.00 | 0.005 | 0% | 547 | 0.03 |
| L4_rewrite | 0.089 | 14% | 553 | 0.46 | 0.190 | 64% | 542 | 0.46 |
| L3_paraphrase | 0.041 | 1% | 551 | 0.26 | 0.111 | 30% | 534 | 0.28 |
| L2_polish | 0.012 | 1% | 556 | 0.11 | 0.013 | 0% | 544 | 0.05 |
| L1_proofread | -0.004 | 0% | 557 | 0.04 | -0.001 | 0% | 545 | 0.01 |

**Same words (400 words)**

| level | hi strength | hi det. | hi n | hi f | en strength | en det. | en n | en f |
|---|---|---|---|---|---|---|---|---|
| G | 0.175 | 98% | 173 | 1.00 | 0.321 | 99% | 178 | 1.00 |
| G_title | 0.166 | 96% | 251 | 1.00 | 0.294 | 99% | 443 | 1.00 |
| O_outline | 0.137 | 89% | 278 | 1.00 | 0.304 | 100% | 425 | 1.00 |
| C_continue k25 | 0.027 | 4% | 277 | 0.25 | 0.151 | 54% | 458 | 0.44 |
| L4_rewrite | 0.083 | 49% | 276 | 0.39 | 0.189 | 69% | 476 | 0.44 |
| L3_paraphrase | 0.020 | 6% | 274 | 0.14 | 0.109 | 36% | 475 | 0.25 |
| L2_polish | 0.004 | 3% | 272 | 0.06 | 0.013 | 1% | 495 | 0.04 |
| L1_proofread | -0.005 | 0% | 279 | 0.03 | 0.002 | 0% | 498 | 0.01 |

* **Primary comparison** (`analysis/analysis.md`, first table): G Hindi 0.150 vs English 0.278, gap -0.126
  (95 % CI -0.135 to -0.118). The pilot gave 0.149 vs 0.248 (pilot dump on Sharanga, not in the repo).
* **At equal tokens Hindi is mostly missed; at equal words it is caught.** G detection at 400 tokens is 32 %
  in Hindi vs 92 % in English, but 98 % vs 99 % at 400 words, because 400 Hindi words is about 1,800 tokens.
  G detection by cutoff:

  | view | cutoff | hi | en |
  |---|---|---|---|
  | same tokens | 200 / 400 / 800 / 1,500 | 10 / 32 / 71 / 97 % | 67 / 92 / 100 / 100 % |
  | same words | 100 / 200 / 400 / 800 / 1,200 | 38 / 75 / 98 / 99 / 99 % | 43 / 77 / 99 / 100 / 100 % |

* **Tokens needed for a median text to reach z > 3** (`analysis/length_trap.csv`, same-tokens view):
  about 120 tokens in English for G / G_title / O_outline, vs about **480-760 in Hindi** (G 482, G_title 543,
  O_outline 758). In the same-words view Hindi needs about 1,130-1,155 tokens, because more of a long text is
  masked.
* **Edits**: L1 and L2 carry essentially no signal in either language; L3 and L4 carry some, Hindi at
  roughly half of English (L4 0.089 vs 0.190, L3 0.041 vs 0.111 at 400 tokens).
* **Equal-f fit** (`analysis/f_fit.csv`, strength = c x f through the origin over edit and continue rows):
  **c_fit about 0.37 in English and 0.18 in Hindi** (e.g. 400 tokens: 0.363 vs 0.178). An edit's signal is
  roughly proportional to how much new text it has, with Hindi's slope about half of English's.

### Calibration: no false alarms on human text

From `results/main/results/fpr_human.csv` and `analysis/calibration.csv`:

* Over all human passages and cutoffs, **44 of 54,485 flagged (0.08 %)**, against 0.13 % expected at z > 3.
* The large human pool stays at or under **0.26 %** in every cell. The small edit-anchor cells reach up to
  1.0 % (English, 1,500 tokens: 2 of 204), which is within noise for that n.
* Hindi human z drifts slightly negative (mean about -0.37 at 1,200 words in the pool), so Hindi is, if
  anything, conservative. The unwatermarked AI control is also calibrated (mean z near 0; at most 2 of 125
  flagged in a cell).

### Repetition masking is a Hindi problem

At 1,200 words (`analysis/strength.csv` `mean_mask_share`, `calibration.csv`): Hindi G text has **70 %** of
positions masked, vs **5 %** in English, and Hindi human text 23 %. Repeated contexts are skipped by the
detector, so a long Hindi AI text scores far fewer tokens than its length suggests. This is a large part of why
long Hindi text gains little. (Why Qwen3's Hindi output repeats so much more than human Hindi is not yet
measured.)

## Anomalies we checked (not bugs)

A diagnostic on the raw generations confirmed these (rerun it with `from_dump.py diagnose`, tables in its
`raw_vs_passage.csv`, `survivorship.csv`, `copying.csv`); they come from the data, not the pipeline
(`analysis/retok.csv` also shows text z and sampled-ids z agree for every level).

* **Long L3/L4 edits mostly copy the source**, in both languages: at 1,200 words L4 strength drops to 0.007
  (hi) and 0.041 (en). The model reproduces more of a long input than of a short one, so f falls with length.
* **Hindi C_continue k50 at 1,200 words** (72 docs) is survivorship: only generations that reached that
  length remain, and those are weak ones.
* **Strength that rises as f falls** at some cutoffs is the same survivorship effect.
* **Hindi same-token C_continue cells** have f near 0 (the 400-token window is still inside the human head),
  so they measure the human part, not the continuation.

## How to read the results

* Compare edit levels **at equal f** (the `f_fit` slope, or `f_curve.csv` bins), not by level name.
* **Flag cells with n < 100** and do not draw conclusions from them.
* **Drop the Hindi same-token C_continue cells.**
* Report strength with its CI; read calibration from the z distribution, not from a handful of flags.

## Where the data lives

| what | where |
|---|---|
| Summary tables, analysis, figures (no text, no keys) | [`results/main/`](../results/main/) in this repo, see its [README](../results/main/README.md) |
| Full dump (generations, passages, scores, per-token state, logs) | GitHub release [`main-run-v1`](https://github.com/Ashutosh1910/indic-watermarking/releases/tag/main-run-v1), `dump_main.tar.gz` |
| Dump layout | [`promptset/JOB.md`](../promptset/JOB.md), "Dump layout" |
| Loading a dump | `promptset/scripts/load_dump.py` (`Dump("dump/main").results_df()`), see JOB.md "Analysis" |
| Analysing it without the GPU (fetch, self-check, re-score, new cutoffs, diagnostics) | `promptset/scripts/from_dump.py`, guide [`promptset/OFFLINE.md`](../promptset/OFFLINE.md) |
| On Sharanga | `/scratch/$USER/wm/indic-watermarking/dump/main`, copy of the results in `~/wm/results/main` |

The release archive contains the main run's watermark keys and human corpus text. The keys are therefore
public and must not be reused; the corpus text is for non-commercial research only.

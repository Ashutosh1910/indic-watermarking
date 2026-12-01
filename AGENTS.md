# Guide for AI agents (and new teammates)

Read [`docs/STUDY.md`](docs/STUDY.md) first: it is the source of truth for what the study is, how it was
run and what it found. Then [`docs/DECISIONS.md`](docs/DECISIONS.md): why every choice was made, so you
don't undo one by accident. This file covers how to work in the repo.

When you make a new decision that changes the study (data, levels, metrics, model, run settings), add a row to
`docs/DECISIONS.md` with the reason, and update `docs/STUDY.md` if results change.

## What the repo is

A research study of SynthID-Text watermark strength in Hindi vs English with Qwen3-14B, across editing levels
(G, G_title, O_outline, C_continue k25/50/75, L1-L4) and lengths (same-words and same-tokens views). The
pipeline is `promptset/`; the watermark library is `synthid/`; results of the main run are in
`results/main/`; the full dump is the GitHub release `main-run-v1`.

## Rules

* **Never commit files derived from corpus text.** The corpora under `data/` keep their authors' copyright
  (non-commercial research only). Anything that embeds them (`work/`, `dump/`, `edit_prompts.jsonl`,
  `human_passages.jsonl`) stays out of git; these paths are gitignored, keep it that way.
* **Never commit watermark keys.** The private key file is `~/wm/keys.private.yaml` on the machine that runs
  the job. `promptset/config/generation.yaml` holds only public demo keys.
* **The main run's keys are public** (they are inside the `main-run-v1` release). A new study run must start
  with fresh keys: move `~/wm/keys.private.yaml` aside so the job creates a new one, and use a new dump name.
* **No prompt text or translation may be written by an LLM.** Prompts come from human datasets; translations
  are IndicTrans2 output used as produced. Reviews may flag or drop rows, never rewrite them.
* **Do not hand-edit `results/`.** Regenerate from the dump with `load_dump.py report` and `analyze.py`.
* Code must not run on Sharanga login nodes; submit with `promptset/job/submit.sh`.
* **Analysis never re-runs the GPU job.** Everything after generation (trimming, scoring, tables, other cutoffs,
  masks, f, FPR, diagnostics) is recomputed from the dump with `from_dump.py` / `analyze.py` / `load_dump.py`
  on CPU (`promptset/OFFLINE.md`). Only new generations or the model's own probabilities need the GPU.
  Write derived outputs to `work/` (gitignored), not into `dump/main`.

## Reading results correctly

* Compare languages by **strength** (z / sqrt(n_scored)), not by z or detection alone: at equal words Hindi
  has about 4.5x the tokens.
* Compare edit levels **at equal f** (share of the text the model wrote): `f_fit.csv` (c_fit about 0.37 en,
  0.18 hi) or `f_curve.csv`.
* Flag cells with **n < 100**; drop the **Hindi same-token C_continue** cells (their window is still inside
  the human head, f about 0).
* Long L3/L4 edits mostly copy the source, and some long-cutoff cells are survivorship (only long generations
  remain). These are known and checked, not bugs. See STUDY.md, "Anomalies we checked".
* Every number you report should name its file and cell in `results/main/`.

## Common tasks

```bash
# tests (CPU, tiny random Qwen3)
python -m pytest promptset/tests -q
python -m pytest synthid/tests -q

# get the full dump (+ tokenizer) and prove it reproduces itself (CPU; guide: promptset/OFFLINE.md)
python promptset/scripts/from_dump.py fetch               # -> dump/main, dump/main/tokenizer (--tokenizer-from DIR offline)
python promptset/scripts/from_dump.py check dump/main
python -c "import sys; sys.path.insert(0,'promptset/scripts'); from load_dump import Dump; print(Dump('dump/main').results_df().shape)"

# re-run the analysis with other settings (CPU, 3 min; uses dump/main/tokenizer)
python promptset/scripts/analyze.py dump/main --out work/analysis --set primary.cutoff=800

# z at other token lengths / without the repetition mask / other detector weights (from saved g-values, seconds)
python promptset/scripts/from_dump.py rescore dump/main --tokens 100,300 --mask none --out work/x.csv
# new word/token cutoffs or trimming rule: re-trim + re-score + re-analyse into a derived dump (CPU, ~1 h)
python promptset/scripts/from_dump.py recut dump/main --out work/recut --words 300,600
# anomaly checks, one document end to end, scoring new text with the run's keys
python promptset/scripts/from_dump.py diagnose dump/main --out work/diag
python promptset/scripts/from_dump.py show dump/main <id>
python promptset/scripts/from_dump.py score dump/main my_edit.txt

# per-token model entropy (GPU, ~1-1.5 h on 2 H200; promptset/ENTROPY.md), then its join to the g-values (CPU)
sbatch promptset/job/entropy_job.sh
python promptset/scripts/from_dump.py entropy dump/main --entropy work/entropy --out work/entropy_analysis

# run the study (GPU server): see promptset/JOB.md
```

## Where things are

| path | what |
|---|---|
| `promptset/config/study.yaml` | the job: streams, filters, regeneration, human sets, edit subsample, analysis |
| `promptset/config/promptset.yaml` | cutoffs, tokens per word, trimming rule |
| `promptset/config/edit_levels.yaml`, `ai_levels_prompts.json` | edit-level build and prompt templates |
| `promptset/config/analysis.yaml` | bootstrap, primary comparison, f bins |
| `promptset/scripts/run_study.py` | one command from prompts to an analysed dump |
| `promptset/scripts/{generate,trim,analyze,load_dump}.py` | the stages and the dump reader |
| `promptset/scripts/from_dump.py`, `promptset/OFFLINE.md` | CPU analysis from the dump: fetch, check, rescore, recut, diagnose, show, score |
| `promptset/job/` | Sharanga and generic GPU setup, submit, precheck |
| `promptset/data/G_prompts.jsonl` | the 473 prompt pairs (946 rows) |

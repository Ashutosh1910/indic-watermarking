# indic-watermarking

How well does a SynthID-Text watermark work in Hindi compared with English? This repo holds the study: how
watermark strength changes with **how much of a text the model wrote** (from full generation down to
proofreading a human text) and with **text length** (in words and in tokens), for Qwen3-14B in Hindi and
English, with false-positive checks on human Hindi and English prose.

**Start here: [`docs/STUDY.md`](docs/STUDY.md)**, the full write-up of the question, data, method, how it was
run and the results. **Why** each choice was made, from the first question to the GPU server and the
release: [`docs/DECISIONS.md`](docs/DECISIONS.md). Working on the repo with an AI agent? See [`AGENTS.md`](AGENTS.md).

## Main result in brief

From the main run ([`results/main/`](results/main/), Qwen3-14B, 473 prompt pairs plus 300 human documents per
language):

* **Hindi carries about half the per-token watermark signal of English.** Strength z / sqrt(n) at 400 tokens
  for text written from a prompt: 0.150 (hi) vs 0.278 (en).
* **At equal tokens Hindi is mostly missed, at equal words it is caught**: 32 % vs 92 % detected at 400
  tokens, 98 % vs 99 % at 400 words (400 Hindi words are about 1,800 tokens). A median Hindi text needs about
  480-760 scored tokens to reach z > 3, against about 120 in English.
* **Light edits erase the signal in both languages** (proofread, polish: about 0); paraphrase and rewrite keep
  some, Hindi at about half of English. Signal is roughly proportional to the share of new text.
* **No false alarms on human text**: 44 of 54,485 human passages flagged (0.08 %, 0.13 % expected).
* **Repetition masking hits Hindi hard**: 70 % of positions in long Hindi AI text are skipped by the
  detector, vs 5 % in English.

## Repository map

| folder | what |
|---|---|
| [`docs/`](docs/) | [`STUDY.md`](docs/STUDY.md): the study write-up; [`DECISIONS.md`](docs/DECISIONS.md): every decision and why |
| [`results/main/`](results/main/) | main-run tables, analysis and figures (no text, no keys) |
| [`promptset/`](promptset/) | the study pipeline: prompt set, edit levels, the GPU job, trimming, scoring, analysis |
| [`synthid/`](synthid/) | SynthID-Text generation and verification library + `python -m demo` CLI |
| [`corpora/`](corpora/) | one loader for every corpus under `data/` (`corpora.get("samalochan")`) |
| [`retokenise-experiment/`](retokenise-experiment/) | how much watermark survives a decode then re-encode round trip |
| `data/` | the human corpora: HindiSamay, Samalochan, Medium (study corpora) and Hindi Aesthetics (registered, not used) |

## Docs by task

| I want to... | read |
|---|---|
| understand the study and results | [`docs/STUDY.md`](docs/STUDY.md) |
| know why something was done this way | [`docs/DECISIONS.md`](docs/DECISIONS.md) |
| see how prompts were sourced, selected and translated | [`promptset/README.md`](promptset/README.md), [`LABELING.md`](promptset/LABELING.md) |
| see how edit levels and human passages are built | [`promptset/EDIT_LEVELS.md`](promptset/EDIT_LEVELS.md) |
| run the study on Sharanga or another GPU server | [`promptset/JOB.md`](promptset/JOB.md) |
| run single steps by hand (generate, trim, verify) | [`promptset/GPU_RUNBOOK.md`](promptset/GPU_RUNBOOK.md) |
| understand the analysis tables and metrics | [`promptset/ANALYSIS.md`](promptset/ANALYSIS.md) |
| work with the full dump (analysis, re-scoring, new cutoffs: CPU only, no re-run) | [`promptset/OFFLINE.md`](promptset/OFFLINE.md); release [`main-run-v1`](https://github.com/Ashutosh1910/indic-watermarking/releases/tag/main-run-v1), layout in [`promptset/JOB.md`](promptset/JOB.md) |

## Data and licenses

The human corpora (HindiSamay, Samalochan, Medium) stay under their authors' copyright: non-commercial
research only, do not redistribute. Prompt sources and their licenses are listed in
[`promptset/README.md`](promptset/README.md). The `main-run-v1` release contains corpus text and the main
run's watermark keys, which are therefore public: never reuse them for a new run.

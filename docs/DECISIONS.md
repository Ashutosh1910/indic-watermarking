# Decision log

Every choice that shaped the study, in the order it was made, with the reason for it and where it lives in
the code or docs. Read [`STUDY.md`](STUDY.md) first for what the study is. This file explains **why** it looks
the way it does, so anyone (or any agent) can continue the work without re-asking.

Dates are 2026. "PR #n" means a pull request in this repo. Decisions marked **(Ashu)** were made by the
project owner; the others were proposed during the work and accepted.

---

## 1. The question (Nov 16-17)

| decision | why | where |
|---|---|---|
| Study **whether a SynthID-Text score measures how much the AI edited a text**, not just "AI or not" | Students and writers ask watermarked models to fix grammar or polish their own drafts. If any contact flags the text, that is a false-accusation risk. An earlier laptop pilot (Qwen3-1.7B on pre-ChatGPT WritingPrompts stories, z > 3.09 = 1 in 1,000 human texts) flagged 0 of 40 grammar fixes, 2 of 21 polishes, 3 of 16 rewrites and 16 of 16 from-scratch texts: the watermark tracks the model's real word choices, not authorship | `README.md`, `docs/STUDY.md` |
| **Add an Indic arm: Hindi** (Tamil considered and dropped) **(Ashu)** | Indic scripts cost far more tokens per word and the model is weaker there, so the "length trap" differs. Hindi is Qwen3's most reliable Indic language; Tamil would need a typo-repair check first and roughly doubles the work | `docs/STUDY.md` |
| **Score-based detector** (weighted-mean g-values, z-test), not a trained classifier | Holding the key, the score needs no training, has a known null (mean 0.5), is transparent and is easy to calibrate per language. The Bayesian detector would need training data per model and key | `synthid/synthid_wm/verify.py` |
| **Keep `ngram_len = 5`**, 30 keys | Matches deployed SynthID. Larger n is more detectable but more brittle to edits; n = 5 is the library default | `promptset/config/generation.yaml` |
| **Always retokenize the final text and score that**, never the generation's token ids | A real detector only sees text. Section 2 checks how much that costs | `promptset/scripts/trim.py`, `analysis/retok.csv` |

## 2. Retokenization drift experiment (Nov 17, PR #1)

**Question:** does decode, then re-encode, give back the same Qwen3 tokens, or does the round trip itself destroy
watermark windows, especially in Hindi?

| decision | why | where |
|---|---|---|
| **Tokenizer only, no model, on a Mac** **(Ashu)** | Drift is a property of the tokenizer. A small model would write broken Hindi that drifts more and overstate the effect, so real human text is the cleaner control | `retokenise-experiment/` |
| **Real human text from a dataset**: IITB English-Hindi parallel news (2018, pre-LLM), Hindi side plus the English side as a baseline **(Ashu)** | Same content and period in both languages; human-written | `retokenise-experiment/README.md` |
| Test copy-paste-style perturbations (NFC/NFD/NFKC, nukta, zero-width stripping, whitespace cleanup), then web Hindi (mC4) for zero-width joiners | These are what happen to real text between generation and detection | `retokenise-experiment/results/` |

**Result.** A plain round trip gives back **100 %** of tokens in both languages. Only outside edits matter:
whitespace cleanup changes **19.9 % of Hindi passages vs 2.3 % of English** (double spaces), but 5-gram
survival stays at 0.99 or higher. Stripping zero-width joiners from web Hindi changes 7.7 % of passages, and
those keep about 90 % of their 5-grams. Our pipeline never strips them. **Consequence:** retokenization is not
a confound for the study. The main run checks this again: text z and sampled-ids z agree for every level
(`results/main/analysis/retok.csv`).

## 3. Code base before the study (Nov 17, PRs #2-#4)

| decision | why | where |
|---|---|---|
| **One extensible corpus loader**, data files untouched **(Ashu)** | Every corpus accessed one way (`corpora.get("samalochan")`); a new dataset is one registration | `corpora/` |
| **SynthID via transformers' own processor**, CLI demo, models downloaded on first use into the standard HF cache **(Ashu)** | Follow the Hugging Face SynthID post and common conventions; don't reinvent the wheel | `synthid/` |
| **Draw the sampling table on CPU** | transformers draws it on the active device, so a text watermarked on a Mac GPU (MPS) failed to verify on CPU. The fix makes Mac and GPU servers agree | `synthid/synthid_wm/watermark.py` |
| Two independent reviewers checked all code with deterministic tests **(Ashu)** | Found 10 small bugs (fixed) and one point that matters: FPR depends on the key set (0.5-2 % at alpha 0.01 across 12 key sets), so **calibrate on human text with the study's own keys**. The study does this | `results/main/results/fpr_human.csv` |

## 4. Where prompts and AI-assist levels come from (Nov 22-23)

| decision | why | where |
|---|---|---|
| **Do not use LMSYS-Chat-1M** | It has no human-written answers, its prompts are short and mostly code, and its license forbids redistribution, which conflicts with a public release | `promptset/README.md` (sources) |
| **Build every AI-assist level from existing human text**: proofread, polish, paraphrase, rewrite, continue (25/50/75 %), write from an outline, write from the title | The standard design (Beemo, MixSet, APT-Eval, LLM-DetectAIve). Each topic then exists at every level, so levels are comparable | `promptset/EDIT_LEVELS.md` |
| **Non-factual writing only** | The watermark can only land where the model has a real choice of word; facts, names and numbers are forced tokens and carry almost no signal whoever wrote them | `promptset/README.md` ("Selection") |
| **Prompts from existing datasets; none written by Claude** **(Ashu)** | Avoid the model's own style in the inputs. English: WritingPrompts, PERSUADE 2.0, plus filtered WildChat, No Robots, Dolly, oasst2. Hindi has no openly licensed creative prompt set, so Aya and Anudesh filtered for creative requests | `promptset/README.md` |
| **Prompts must ask for long outputs** **(Ashu)** | Short outputs can't reach the long cutoffs. Short-form prompts (poems, lists, emails) are filtered out and a word target is added ("Write about {n} words." / "लगभग {n} शब्दों में लिखें।"), tiers 400 and 1,300 words | `promptset/config/promptset.yaml` |
| **Known biases written down with a fix each**: genre mismatch (match genres across languages), light edits mostly copy (measure f), Hindi tokens (compare at equal tokens too) | These became the f metric, the story/essay matching and the two length views | `docs/STUDY.md` |

## 5. Building the prompt set (Nov 23-27, PRs #6, #9)

| decision | why | where |
|---|---|---|
| **Translate every prompt into the other language with IndicTrans2 1B**, machine-only, used exactly as produced | Hindi-native prompts are thin (opinion 3, personal 2), so translations balance the genres; each prompt then exists in both languages as a pair. IndicTrans2 over NLLB-200: better on Hindi, and NLLB is CC BY-NC. The build script refuses hand-corrected text | `promptset/scripts/translate_indictrans2.py`, `build_promptset.py` |
| **Reviews may flag or drop a translation, never rewrite it** | Keeps every text machine-made and reproducible. 37 of 517 dropped, mostly for one mistranslated key word ("alien" as "foreigner") | `promptset/data/work/translation_review.jsonl` |
| **Translation on a Colab T4** instead of the Mac | The Mac ran at about 24 s per prompt (memory swapping, and the KV cache had to be off for IndicTrans2 on newer transformers) | `promptset/notebooks/translate_colab.ipynb` |
| **Keep/genre labels by an LLM check, one prompt at a time** | Keyword rules alone let through factual and short-form requests. The labels are judgement, so they are saved and can be redone | `promptset/LABELING.md`, `data/work/labels/` |
| **Drop duplicate pairs** (keep the Hindi-native copy) and prompts under 5 words | Some sources carry the same prompt in both languages (Anudesh; Dolly vs Aya's Hindi Dolly) | `promptset/data/validation.md` |
| Final: **473 pairs, 946 rows**, 4 genres, pilot/main/reserve splits | 517 selected, 44 dropped | `promptset/data/G_prompts.jsonl` |
| **Length acceptance rule: "95 % or one sentence of slack"** **(Ashu, Nov 23)**: accept n >= min(0.95 N, N - 30 words), or 38 / 137 tokens | A pure 95 % rule rejected most short human Hindi passages (acceptance at 100 words rose from 28 % to 88 % on Samalochan); one sentence of slack keeps cuts at sentence ends without big losses | `promptset/config/promptset.yaml`, `trim.py` |
| **Study corpora: HindiSamay + Samalochan (hi), filtered Medium (en)**; Hindi-Aesthetics dropped | Hindi-Aesthetics had its punctuation stripped upstream, so it isn't natural prose and can't be cut at sentence ends | `promptset/EDIT_LEVELS.md` ("Study corpora") |
| **Two coarse genres, story and essay, 50/50 in both languages**; Samalochan genre by a fixed rule (fiction column or a "कहानी" header = story) | Genre changes how much freedom the model has; matching removes it as a confound. Samalochan has no genre field | `corpora/datasets.py` |
| **Edit inputs are verbatim human prefixes cut at a sentence end**, wording only from fixed kit templates | Nothing in the inputs is written by us except the fixed wrapping | `promptset/config/ai_levels_prompts.json` |

## 6. Study design review before any GPU run (Nov 27, PR #10)

| decision | why | where |
|---|---|---|
| **Headline metric: per-token strength z / sqrt(n_scored)** **(Ashu)** | At equal words Hindi has about 4.5 x the tokens, so its z is about 2 x higher from arithmetic alone. Strength separates the signal per token from the number of tokens | `promptset/ANALYSIS.md` |
| **Measure f, the share of the text the model actually wrote, and compare levels at equal f** **(Ashu)** | Copied tokens carry no watermark, so z ≈ c x f x sqrt(n). A level name says little: how much L1 changes depends on how many errors the source has. f is computed after the run by aligning output and input (NFC and whitespace normalised so Unicode noise doesn't count as change) | `promptset/scripts/analyze.py` |
| **Model: Qwen3-14B** **(Ashu)** | Better Hindi than 8B, so fewer truncated or looping long rewrites. Same tokenizer as every Qwen3 size, so nothing else changes. About 1.7-2 x slower than 8B | `promptset/config/generation.yaml` |
| **G_title and O_outline as the matched 100 %-AI arm**; the G prompt set as a second arm | G prompts are other topics in 4 genres, while edits are story/essay of the same documents; G_title writes from the same document's title | `promptset/config/study.yaml` |
| **The pilot covers every level** (8 documents per language as `split=pilot`) | Originally every edit row was `main`, so the pilot would have tested only 36 G rows and none of the long Hindi edits, which are the riskiest and most expensive part | `study.yaml` `build_inputs.edit.pilot_docs` |
| **Pre-registered primary comparison**: Hindi minus English strength, same-tokens, 400 tokens | Many cells; one comparison fixed in advance avoids picking the best-looking one | `promptset/config/analysis.yaml` |
| **CIs by cluster bootstrap over documents / prompt pairs** | Cutoffs of one text are nested prefixes and levels share documents, so passages aren't independent | `promptset/ANALYSIS.md` |
| **Human FPR read from the z distribution**, not flag counts | Only about 3-5 flags are expected per cell at z > 3, too few to compare languages | `analysis/calibration.csv` |
| **Two length views from the same generations** (same words, same tokens) | No extra GPU cost; neither view alone isolates language | `promptset/config/promptset.yaml` |
| **Unwatermarked control on G only** | Cheap AI-text FPR and no-watermark baseline; widen it for matched edit controls if needed | `study.yaml` `streams.ctrl` |
| **Private keys made by the job**, never committed | The public demo keys in `generation.yaml` would make detection meaningless | `~/wm/keys.private.yaml` (see JOB.md "Keys") |
| **One resumable command from prompt files to an analysed dump**; edit prompts and human pool built inside the job | The edit prompts embed corpus text, so they can't be in git and must be built on the server. Resuming makes crashes and time limits harmless | `promptset/scripts/run_study.py`, `promptset/JOB.md` |

## 7. The GPU server: Sharanga (Nov 27-29, PRs #11-#17)

### How to work on it

```bash
ssh <user>@hpc.bits-hyderabad.ac.in
cd /scratch/$USER/wm/indic-watermarking && source promptset/job/sharanga.env
git pull                                   # always run the latest main
WM_TIME=03:00:00 bash promptset/job/submit.sh --dump dump/pilot           # check + pilot
bash promptset/job/submit.sh --dump dump/main --set filters='[split=pilot,main]'   # full run
cat dump/main/status.txt                   # health every 15 min
grep -h "ms/step" dump/main/logs/gen.wm.a0.s*.log | tail -6                # speed per decoding step
touch /scratch/$USER/wm/STOP && scancel <jobid>                            # stop without requeue
```

Full reference: [`promptset/JOB.md`](../promptset/JOB.md), "On Sharanga".

| decision | why | where |
|---|---|---|
| **Everything large on `/scratch/$USER/wm`**; only keys and a copy of results in `$HOME` | `$HOME` is 40 GiB and was nearly full (1.7 GiB free); the 30 GB weights and venv can't go there. Scratch is unlimited but not backed up | `promptset/job/sharanga.env` |
| **Touch scratch files at every job start** (`wm_refresh` otherwise) | Scratch deletes files 15 days after their last modification | `sharanga.env` |
| **Setup on the login node (downloads only); jobs run offline** (`HF_HUB_OFFLINE=1`) | Code must not run on login nodes, and internet from compute nodes isn't documented | `promptset/job/setup_sharanga.sh` |
| **23 h 50 min jobs that requeue themselves 15 min before the limit, in place** (same job id), up to 8 times | Fits every partition's 1-day limit. A first version resubmitted a new job, which failed because the shared account was at its submit limit; requeue in place doesn't count as a new submission | `promptset/job/submit.sh`, `run_study.sh` (PRs #11, #16) |
| **Default 2 x H200 (`gpu_h200_8`), 4 CPUs and 80 GB per GPU, generic `gpu:N`** | QoS allows 2 GPUs, 12 CPUs and 300 GB per user. Qwen3-14B fits one card, so each GPU runs its own process and time falls almost linearly. Sharanga refuses more than 4 CPUs per H200 | PRs #12, #15 |
| **Edit levels on 200 of 300 documents per language** **(Ashu)** | Cut the run from about 30M to 23M max new tokens (Hindi edits are most of the cost) while keeping each level large; same documents at every level and view | `study.yaml` `edit_subsample` (PR #12) |
| **Live status block every 15 min** in the job log and `dump/<name>/status.txt` **(Ashu asked: catch a bad run early)** | Shows progress, tok/s, ETA, EOS share, Hindi outputs not in Devanagari, failures, and a z check of the newest watermarked and unwatermarked rows, ending `STATUS OK` or `WARN` | `promptset/scripts/watch_study.py` (PR #12) |
| **GPU precheck at the start of the first job** | A broken GPU or model cache fails in minutes with `== PRECHECK FAILED`, before booking hours of study | `promptset/job/precheck.sh` (PR #13) |
| **Jobs named `ashutosh`, logs `logs/ashutosh.<jobid>.out`, mail on BEGIN/END/FAIL/REQUEUE** | The cluster account is shared, so the name shows whose job it is; the mail address stays in `~/wm/mail`, not the public repo | PR #14 |
| **Watermark only the top-40 candidates** | transformers' SynthID hashes all 152k vocab entries x 30 keys every step, but sampling only ever picks among the top 40. Same output distribution (within 5e-7), same detection; one step on CPU went from 1,459 ms to 7 ms | `synthid/` + `generate.py` (PR #16) |
| **Load weights straight to the GPU** | Each GPU process held a CPU copy while loading; the job's RAM peaked at 96 of 96 GB | PR #16 |
| **Fuller batches**: merge rows with close `max_new_tokens`, up to 64 rows per batch on H200 | The first pilot ran about 50 ms/step at 7-15 rows (about 96 tok/s per GPU): the GPU was mostly idle. After the change about 325 tok/s | PR #17 |
| **Stay on transformers; vLLM rejected** | vLLM would batch better, but porting the SynthID processor is days of work with a risk to the watermark itself. Run time is driven by long Hindi rows holding up each batch; fuller batches were enough to fit one job | thread record; `generate.py` |
| **One retry per length failure** (2 attempts in all), not 3, and not none | The first pilot showed a 3rd attempt rescues almost nothing (ctrl 20 -> 19). Dropping retries entirely was considered to save time and rejected: in the main run the retry recovered 551 of 5,400 watermarked ids (10 %) and 83 of 397 control ids (21 %) at their largest cutoff | `study.yaml` `regen.max_attempts: 1` |

### Pilots

* Each fresh pilot needs **its own `--dump` folder**: the job skips finished work in an existing dump.
* **The first pilot** found the speed problems above (and confirmed the watermark: Hindi 100 %-AI mean z 5.3).
  Strength: Hindi 0.125 vs English 0.281; Hindi z > 3 in 69 % vs English 100 %, unwatermarked z near 0 in both.
* **Pilot 3** (after the batching speedup, `WM_TIME=01:00:00`, requeued once and finished): English z > 3
  97 %, Hindi 67 %, unwatermarked 0 %. Strength 0.149 (hi) vs 0.248 (en) for G. This cleared the main run.
* Pilot dumps stay on Sharanga (`dump/pilot*`); they are not in the repo.

### Main run

* `bash promptset/job/submit.sh --dump dump/main --set filters='[split=pilot,main]'` on 2 x H200, Slurm job
  476015, 2026-11-29 02:09 to 19:44 UTC in one job (`results/main/manifest.json`). Pilot rows are generated
  again so main stands alone.
* **An out-of-memory kill near the end of the job** (scoring held all per-token details in host RAM) lost no
  rows, because everything generated was already on disk. Fixed in **PR #18** (80 GB per GPU, streamed
  scoring, capped scoring workers).

## 8. After the run (Nov 29-30)

| decision | why | where |
|---|---|---|
| **Check completeness first**: `failures/missing.*.txt` (selected rows never generated) and `dropped.*.jsonl` | Missing is 0. Dropped ids (4,849 wm, 314 ctrl) lost only their largest cutoff; smaller cutoffs are used | `results/main/report.md` ("Failures") |
| **Diagnose the Hindi anomalies on the raw generations before trusting the tables** | Several cells looked odd (long edits weaker than short ones, strength rising as f falls, a Hindi continue cell at 1,200 words). The diagnostic confirmed raw generations agree with the scored passages, so these are real properties of the data: long L3/L4 edits mostly copy the source; the odd long cells are survivorship (only generations that reached that length remain) | `docs/STUDY.md` ("Anomalies we checked") |
| **Reading rules**: compare at equal f (c_fit about 0.37 en, 0.18 hi), flag cells with n < 100, drop the Hindi same-token C_continue cells | Those cells have f near 0 (the token window is still inside the human head) or too few passages | `docs/STUDY.md`, `AGENTS.md` |
| **Download with rsync** from Sharanga to a Mac (`~/wm/results/main` for the tables, `/scratch/$USER/wm/indic-watermarking/dump/main` for the dump) | Resumable, and the dump is about 1.8 GB | e.g. `rsync -avP <user>@hpc.bits-hyderabad.ac.in:/scratch/<user>/wm/indic-watermarking/dump/main/ ~/wm_results/dump_main/` |
| **Tables in git (`results/main/`), full dump as a GitHub release asset** | Files over 100 MB can't go in git; the tables are small and contain no text or keys | `results/main/`, release `main-run-v1` |
| **Publish the full dump as is, publicly** **(Ashu, Nov 30)** | The team needs the generations and passages for further analysis. It contains the watermark keys and corpus text, so **the main-run keys are now public**: a new run must use fresh keys (JOB.md "Keys"), and the corpus text stays non-commercial research use | release `main-run-v1` |
| **Analysis runs from the dump alone, never by re-running the job** **(Ashu, Nov 30)** | The next phase is investigation by the team on laptops. Everything after generation is CPU work on saved data: the dump has every generation (text and ids), passage, score, per-token g-value and mask, and the keys; the only missing pieces were the tokenizer (now saved by `fetch`) and the job's human input files (rebuilt exactly). `from_dump.py check` proves the dump reproduces itself; `analyze.py` rebuilds `results/main/analysis` byte-identically. Only new generations and the model's own probabilities (entropy, log-probs: not stored) need the GPU | `promptset/scripts/from_dump.py`, `promptset/OFFLINE.md` |
| **Entropy pass as the mechanism test** **(Ashu, Dec 1)** | Hindi carries about half of English's strength per token; the hypothesis is that word-internal Hindi tokens are near-certain steps where tournament sampling cannot move probability. One forward pass of the run's model over the saved prompts + sampled ids gives the per-step distribution (no sampling, no keys); joined to the saved g-values it tests whether strength per token depends on the model's uncertainty the same way in both languages. Predictor: `coll_s` = 1 - sum p^2 of the sampling distribution (T 0.7, top-k 40) | `promptset/scripts/entropy_pass.py`, `promptset/job/entropy_job.sh`, `from_dump.py entropy`, `promptset/ENTROPY.md` |

## Open points and known limits

* **HindiSamay and Medium texts are on public `main`** (merged with PR #5) although their READMEs say not to
  redistribute; removing them now would still leave them in git history. Owner's call.
* Results hold for one setup: Qwen3-14B, ngram 5, 30 keys, temperature 0.7, top-k 40. An ngram-3 arm would
  test how much of the Hindi masking gap comes from 5 tokens being about one Hindi word of context.
* Hindi same-tokens passages are the opening of a text (1,500 tokens is about 330 Hindi words).
* Hindi and English edit templates may push the model to different intensities; f handles this in the
  analysis, but "L2 in Hindi" is not the same edit as "L2 in English".
* Hindi outputs that switch out of Devanagari are rejected by the script check (the live status showed 0 %
  in the main run); acceptance per cutoff is in `results/main/results/acceptance.csv`, reasons per passage in
  the dump's `trim/*.jsonl` (`reject_reason`).

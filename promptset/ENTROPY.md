# Entropy pass: does the model's uncertainty explain the Hindi watermark gap?

The main run found that a Hindi token carries about half the watermark signal of an English token (strength
0.150 vs 0.278 for G at 400 tokens). SynthID's tournament sampling can only shift probability where the
model is unsure: at a step where one token has nearly all the probability, every candidate in the tournament
is that token and the g-value is pure chance. The hypothesis: Qwen3's tokenizer splits Hindi words into
several pieces, and once the first piece is chosen the rest of the word is nearly certain, so many Hindi
tokens are low-entropy steps that cannot carry signal.

The dump has the sampled token ids but not the model's probabilities. This pass gets them with one forward
pass of Qwen3-14B over each saved prompt + generation (no sampling, no keys, nothing new to keep private),
then joins them to the saved g-values on CPU:

* per-token strength against the sampling distribution's `coll_s = 1 - sum p^2` (temperature 0.7, top-k 40,
  as in the run): if the curve is the same for both languages and only the mix of low- vs high-entropy steps
  differs, the gap is explained by entropy (`decomposition.csv` gives the share);
* the same split by word-initial vs word-internal token (`bins_word.csv`): the tokenizer hypothesis directly;
* ctrl (unwatermarked) text should show strength about 0 at every entropy level.

## Run it on Sharanga

Same setup as the main run (venv, weights and repo under `/scratch/$USER/wm`, see `JOB.md`); the job reads
`dump/main` in the repo there. From the login node:

```bash
cd /scratch/$USER/wm/indic-watermarking
git pull                                             # this script
ls dump/main/gen/wm dump/main/tokens                 # the main run's dump must still be there (see below)
sbatch promptset/job/entropy_job.sh                  # 2x H200, 4 h walltime; log logs/ashutosh-entropy.<jobid>.out
squeue -u $USER                                      # watch; per-GPU progress: tail -f work/entropy/shard0.of2.log
```

Optional timing check first (about 10 minutes, and its rows are kept for the full run):
`ENT_LIMIT=40 sbatch --time=00:30:00 promptset/job/entropy_job.sh`.

When it ends, the analysis is in `work/entropy_analysis/` (`summary.md` first) and copied to
`~/wm/results/entropy/`. The raw per-token data (`work/entropy/*.jsonl`, about 0.5 GB) stays on `/scratch`;
copy it with rsync if you want to redo the analysis on a laptop:

```bash
rsync -av sharanga:/scratch/<user>/wm/indic-watermarking/work/entropy/ work/entropy/
python promptset/scripts/from_dump.py entropy dump/main --entropy work/entropy --out work/entropy_analysis --per-token
```

If `dump/main` was purged from `/scratch` (15 days after its last change), fetch it again on the login node:
`python promptset/scripts/from_dump.py fetch --tokenizer-from Qwen/Qwen3-14B` (downloads only).

Other partitions: `sbatch -p gpu_a100_8 --qos=qos_gpu_a100 promptset/job/entropy_job.sh` (80 GB cards: add
`ENT_TOKEN_BUDGET=32768`). It is resumable: a killed or timed-out job requeues itself and skips finished rows;
`sbatch` the same command again to resume by hand. `touch /scratch/$USER/wm/STOP` stops requeueing.

## Size and time

What runs: every generation that has a scored passage in `tokens/` (wm 12,299, ctrl 853: 13,152 sequences),
39.4M tokens in total (17.6M prompt tokens, 21.8M generated; Hindi 30.4M of them, because Hindi edit
prompts carry the ~6k-token source text). Longest sequence 12.6k tokens, median 1.7k.

Compute: about 1.1e18 FLOPs (2 x 13.2B non-embedding parameters per token, plus ~0.09e18 attention). An H200
runs a bf16 forward at roughly 150-350 TFLOP/s in practice, so on 2 GPUs: **about 30-65 minutes of forward
passes**, plus ~5 minutes to load the model and ~1 minute of CPU analysis at the end (45 s on the real dump): **about 1-1.5 h in
all**, not counting the queue. This is a guess from FLOPs; the shard logs print tok/s and an ETA after the first
batches, and the timing check measures it. The main run's generation took ~20 h because sampling is one step
per token; a forward pass scores thousands of tokens per step.

Memory: 30 GB weights per GPU; at most 64k padded tokens per pass, logits computed 2,048 positions at a time
in fp32 (~1.2 GB). On OOM a batch is split in two and retried.

## What is recorded

`entropy_pass.py` docstring has the full list. Per generated token: `ent` (entropy, T = 1), `p1`, `lp`
(log-prob of the sampled token), `rank`, and for the sampling distribution `ent_s`, `p1_s`, `coll_s`,
`ps_tok`. Check in the log: `in_topk` should be ~100% (the run sampled from the top-40), and
`prompt_len_mismatch` 0; otherwise the prompts were not rebuilt as in the run.

How tokens are matched: `tokens/` holds the re-tokenised trimmed passage, not the sampled ids. The analysis
aligns the two and uses a scored token only when it and its 4 context tokens map onto consecutive sampled
tokens (its g-value was computed over exactly what the model produced). Coverage per text is in `texts.csv`;
human heads of C_continue passages drop out, which is right (no watermark there).

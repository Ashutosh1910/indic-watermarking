# Main run results (`dump/main`, Qwen3-14B)

The summary outputs of the main study run, copied from `~/wm/results/main` on Sharanga. Numbers and figures
only: no passage text and no watermark keys. The full dump (generations, passages, per-token state, logs) is
the release [`main-run-v1`](https://github.com/Ashutosh1910/indic-watermarking/releases/tag/main-run-v1).
What the study is and what these numbers say: [`docs/STUDY.md`](../../docs/STUDY.md).

Run: Slurm job 476015 on 2 x H200, 2026-11-29 02:09 to 19:44 UTC, code at `16b97b3`,
`filters=[split=pilot,main]`, z threshold 3.0 (`manifest.json`).

| file | what |
|---|---|
| `report.md` | job report: generation per stream and level, human FPR, detection rates, trimming acceptance, failures |
| `manifest.json` | config sha, model, GPUs, input sha256s, versions, git commit, every stage with seconds |
| `results/generation.csv` | rows, EOS share and new tokens per stream x language x level x attempt |
| `results/acceptance.csv` | trimming acceptance per cutoff |
| `results/detection_rates.csv`, `_by_view.csv`, `_raw.csv` | detection rates per cell; `_raw` on the untrimmed generations |
| `results/fpr_human.csv` | false-positive rate on human text per set x language x cutoff, with Wilson CIs |
| `analysis/analysis.md` | the analysis: primary comparison first, then every table and the caveats |
| `analysis/strength.csv` | strength and detection per stream x level x k x language x view x cutoff, clustered CIs, mean f, mask share |
| `analysis/lang_gap.csv` | Hindi minus English strength with CIs (`primary` marks the pre-registered rows) |
| `analysis/calibration.csv` | human and control z distribution: mean, sd, KS distance, FPR |
| `analysis/f_curve.csv`, `f_fit.csv` | strength by share of new text f, and the slope c of strength = c x f |
| `analysis/length_trap.csv` | tokens and words a level needs before its median text reaches z > 3 |
| `analysis/retok.csv` | z of the decoded text vs z of the sampled ids (they agree) |
| `analysis/passages.csv` | one row per scored passage (ids, view, cutoff, n, z, strength, f, mask share); no text |
| `analysis/figures/*.png` | detection vs cutoff (both views), strength vs f, human z histograms |

Column definitions: [`promptset/ANALYSIS.md`](../../promptset/ANALYSIS.md). Rebuild any of these from the
dump with `python promptset/scripts/load_dump.py report dump/main` and
`python promptset/scripts/analyze.py dump/main` (after `python promptset/scripts/from_dump.py fetch`; the
analysis tables come out byte-identical). Further analysis without the GPU: [`promptset/OFFLINE.md`](../../promptset/OFFLINE.md).

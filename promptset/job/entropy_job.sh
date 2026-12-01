#!/usr/bin/env bash
# GPU job: per-token entropy of Qwen3-14B over the main run's saved generations (entropy_pass.py), then the
# CPU join to the g-values (from_dump.py entropy). Forward passes only: no sampling, no keys, no new dump.
#
#   sbatch promptset/job/entropy_job.sh                      # Sharanga defaults below (2x H200, 4 h)
#   sbatch -p gpu_a100_8 --qos=qos_gpu_a100 promptset/job/entropy_job.sh
#   ENT_LIMIT=40 sbatch --time=00:30:00 promptset/job/entropy_job.sh   # timing check: 40 rows per stream and GPU
#
# Resumable: every finished batch is on disk (fsync). If the job is killed or hits the time limit, it
# requeues itself (same job id) and carries on; or just sbatch the same command again.
# Environment (optional): ENT_DUMP (default dump/main), ENT_OUT (default work/entropy), ENT_ANALYSIS (default
# work/entropy_analysis), ENT_STREAMS (default wm,ctrl), ENT_TOKEN_BUDGET (default 65536), ENT_LIMIT,
# ENT_EXTRA (more entropy_pass.py args), WM_ENV (default promptset/job/sharanga.env), WM_MAX_CHAIN.
#
#SBATCH -p gpu_h200_8
#SBATCH --qos=qos_gpu_h200
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=ashutosh-entropy
#SBATCH --output=logs/ashutosh-entropy.%j.out
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@300
#SBATCH --requeue
set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO"
WM_ENV="${WM_ENV:-$REPO/promptset/job/sharanga.env}"
if [[ -f "$WM_ENV" ]]; then
  # shellcheck disable=SC1090
  source "$WM_ENV"
  wm_refresh "$REPO" || true
fi
if [[ -z "${WM_ONLINE:-}" ]]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi
VENV="${VENV:-$REPO/.venv}"
# shellcheck disable=SC1091
[[ -f "$VENV/bin/activate" ]] && source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

DUMP="${ENT_DUMP:-dump/main}"
OUT="${ENT_OUT:-work/entropy}"
ANA="${ENT_ANALYSIS:-work/entropy_analysis}"
mkdir -p "$OUT" logs
echo "[$(date -u +%FT%TZ)] host $(hostname) job ${SLURM_JOB_ID:-none} restart ${SLURM_RESTART_COUNT:-0} commit $(git rev-parse --short HEAD 2>/dev/null || echo none)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv 2>/dev/null || true
for f in "$DUMP/config/run_config.yaml" "$DUMP/tokens/wm.jsonl.gz" "$DUMP/gen/wm"; do
  [[ -e "$f" ]] || { echo "missing $f: is the main run's dump at $DUMP? (ENT_DUMP=...)"; exit 2; }
done

NG=$(python -c "import torch; print(torch.cuda.device_count())")
(( NG >= 1 )) || { echo "no GPU visible"; exit 2; }
extra=(--streams "${ENT_STREAMS:-wm,ctrl}" --token-budget "${ENT_TOKEN_BUDGET:-65536}")
[[ -n "${ENT_LIMIT:-}" ]] && extra+=(--limit "$ENT_LIMIT")
# shellcheck disable=SC2206
[[ -n "${ENT_EXTRA:-}" ]] && extra+=($ENT_EXTRA)

pids=()
for (( i = 0; i < NG; i++ )); do
  CUDA_VISIBLE_DEVICES=$i python promptset/scripts/entropy_pass.py --dump "$DUMP" --out "$OUT" \
    --shard "$i/$NG" "${extra[@]}" > "$OUT/shard$i.of$NG.log" 2>&1 &
  pids+=($!)
  echo "shard $i/$NG: pid ${pids[-1]}, log $OUT/shard$i.of$NG.log"
done
# echo progress from the shard logs into the job log every 10 min
( while sleep 600; do for (( i = 0; i < NG; i++ )); do echo "shard $i: $(tail -n1 "$OUT/shard$i.of$NG.log" 2>/dev/null)"; done; done ) &
MON=$!
trap 'echo "[$(date -u +%FT%TZ)] TERM: stopping shards after their current batch"; kill -TERM "${pids[@]}" 2>/dev/null' TERM INT
CODE=0
for p in "${pids[@]}"; do
  set +e; wait "$p"; c=$?; if (( c > 128 )); then wait "$p"; c=$?; fi; set -e
  (( c != 0 )) && CODE=$c
done
kill "$MON" 2>/dev/null || true
for (( i = 0; i < NG; i++ )); do echo "shard $i: $(tail -n1 "$OUT/shard$i.of$NG.log")"; done
echo "[$(date -u +%FT%TZ)] entropy pass exit $CODE (0 = done, 130 = stopped: resubmit to resume)"

if (( CODE != 0 )); then
  if [[ -n "${SLURM_JOB_ID:-}" && ! -e "${WM_ROOT:-/nonexistent}/STOP" && ${SLURM_RESTART_COUNT:-0} -lt ${WM_MAX_CHAIN:-8} \
        && ( $CODE -eq 130 || $CODE -eq 143 ) ]]; then
    echo "requeueing job $SLURM_JOB_ID to resume (to stop: touch \$WM_ROOT/STOP)"
    scontrol requeue "$SLURM_JOB_ID" || echo "requeue refused: resume by hand with the same sbatch command"
  fi
  exit "$CODE"
fi

[[ -n "${ENT_LIMIT:-}" ]] && { echo "timing check only (ENT_LIMIT): no analysis"; exit 0; }
echo "[$(date -u +%FT%TZ)] analysis (CPU): $ANA"
python promptset/scripts/from_dump.py entropy "$DUMP" --entropy "$OUT" --out "$ANA"
if [[ -n "${WM_RESULTS:-}" ]]; then
  dest="$WM_RESULTS/entropy"; mkdir -p "$dest"
  cp "$ANA"/*.md "$ANA"/*.csv "$OUT/runs.jsonl" "$dest/" && echo "copied the analysis to $dest"
fi
echo "[$(date -u +%FT%TZ)] done"

#!/bin/bash
# Training-curve run (deployment-length phase, 2026-10-10): ONE long constant-LR run whose snapshots are
# each a valid run of that length, used to find where training stops improving.
# Usage (inside a 2- or 4-GPU Slurm allocation): bash run_curve.sh <name>
#   env CURVE_DATA     dataset folder under annotated_datasets (required)
#       CURVE_SCHED    off (blurred groups never used = clean-only) | annot (Ambient-o per-image thresholds) | none
#                      | file:<path> (a t_schedule JSON file, e.g. a searched per-group schedule).
#                      A name or path, not JSON: sbatch --export splits values at commas.
#       CURVE_DROPOUT  0.05 for CelebA (EDM FFHQ-64), 0.25 for AFHQ (EDM AFHQv2-64)   (required)
#       CURVE_MIMG     total length in Mimg (default 20.48 = 40 snapshots of 512 kimg). Raising it later
#                      and resubmitting continues exactly where the run stopped.
#       CURVE_LR_RAMP  LR warm-up in kimg (default 100; a scaled-down copy of a run scales it by the same factor)
#       CURVE_AMBIENT  ambient loss target: floor (default since 2026-12-27; Ambient-o paper, ImageNet code) | legacy (earlier runs)
#       CURVE_SNAP     snapshot every N ticks of 64 kimg (default 8 = 512 kimg; shortfull.sh uses 2 = 128 kimg)
#       CURVE_EXTRA    extra train.py flags (Ambient-o arm: --cls_ema_window=1, as every *_ambo run)
#
# Settings are EDM's 64x64 recipe (FFHQ/AFHQv2-64, Karras et al. 2022, Table 7 + README), every one passed
# explicitly because train.py's defaults are the old CIFAR/1e-3/10-Mimg-ramp values:
#   DDPM++ with cres 1,2,2,2 (61.8M params), batch 256 over 4 GPUs (64/GPU, no accumulation), lr 2e-4,
#   EMA half-life 0.5 Mimg with ramp ratio 0.05, augment 0.15, fp32 with TF32 off.
#   Deviations (disclosed): 100-kimg linear warm-up instead of EDM's 10 Mimg (EDM's would put half of
#   the curve inside the ramp; same as the *_wu runs), gradient clipping 1.0 (Ambient-o's code).
# Nothing in these settings depends on the planned total: warm-up and EMA use images seen so far, the
# schedule is static, the LR is constant. So the snapshot at k kimg IS a k-kimg run.
#
# Snapshot grid: tick = 64 kimg = exactly 250 steps of 256, snapshot and state dump every 8 ticks = 512 kimg.
# KEEP_SNAPSHOTS=1 keeps every network snapshot (~250 MB each); only state dumps are pruned (last 2 kept).
# Never deletes anything else. Resumes from the newest state dump, so chaining jobs past the 1-day limit
# (or extending CURVE_MIMG) needs no other step.
set -u
export AMBIENT_BASE=${AMBIENT_BASE:?set AMBIENT_BASE}
NAME=${1:?usage: run_curve.sh <name>}
: "${CURVE_DATA:?}" "${CURVE_DROPOUT:?}"
MIMG=${CURVE_MIMG:-20.48}
export PATH=${AMBIENT_BASE}/miniconda3/envs/ambient/bin:$PATH
# Blackwell cards need a newer torch than envs/ambient's 2.6. B200 (sm_100): only runs listed in
# generated/pareto/blackwell_ok.txt (one name per line) train there, with envs/ambient_bw = the same packages with
# torch 2.7.1+cu128. Scoring never runs there, so every FID/MIND number comes from one software stack.
# RTX PRO 6000 (sm_120): not used -- NCCL hit an illegal memory access there (node5204, 2026-10-18).
GPU0=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
case "$GPU0" in
    *B200*)
        if grep -qx "$NAME" "${AMBIENT_BASE}/generated/pareto/blackwell_ok.txt" 2>/dev/null; then
            export PATH=${AMBIENT_BASE}/miniconda3/envs/ambient_bw/bin:$PATH
            echo "B200 GPU: training with envs/ambient_bw"
        else
            echo "ERROR: $NAME is not cleared for B200 GPUs; torch 2.6 cannot run here"; exit 1
        fi ;;
    *"RTX PRO 6000"*) echo "ERROR: RTX PRO 6000 GPUs are not used (see run_curve.sh)"; exit 1 ;;
    *) CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
       if [ "${CC%%.*}" -ge 10 ] 2>/dev/null; then   # any other Blackwell card (B300, ...): torch 2.6 has no kernels
           echo "ERROR: $GPU0 (compute capability $CC) is not supported by envs/ambient (torch 2.6)"; exit 1; fi ;;
esac
export PYTHONPATH=${AMBIENT_BASE}/ambient-omni/pixel-diffusion
export HF_HOME=${AMBIENT_BASE}/.cache/huggingface TORCH_HOME=${AMBIENT_BASE}/.cache/torch
export MASTER_ADDR=localhost MASTER_PORT=$((31000 + RANDOM % 900))
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_MODE=offline
export KEEP_LAST_DUMPS=2 KEEP_SNAPSHOTS=1
cd "${AMBIENT_BASE}/ambient-omni/pixel-diffusion" || exit 1

DATA="${AMBIENT_BASE}/annotated_datasets/${CURVE_DATA}"
RUNDIR="${AMBIENT_BASE}/train_outputs/curve/${NAME}"
FINAL_KIMG=$(awk "BEGIN{printf \"%d\", ${MIMG}*1000}")
if ls "$RUNDIR"/network-snapshot-*.pkl >/dev/null 2>&1; then
    LAST=$(ls -1 "$RUNDIR"/network-snapshot-*.pkl | sort -V | tail -1 | sed 's/.*snapshot-0*\([0-9][0-9]*\)\.pkl/\1/')
    if [ "${LAST:-0}" -ge "$FINAL_KIMG" ]; then echo "$NAME already at ${LAST} kimg >= ${FINAL_KIMG}; nothing to do."; exit 0; fi
fi
NGPU=$(python -c "import torch;print(torch.cuda.device_count())")
# Total batch is always 256; 2 GPUs = 128 each, 4 GPUs = 64 each (no accumulation either way). A run may move
# between the two at a resume.
# Slurm has handed a job asking for 2 GPUs only 1 (node4400, 2026-10-18): requeue (up to 3 times) instead of dying.
case "$NGPU" in 2|4) ;; *)
    echo "ERROR: curve runs need 2 or 4 GPUs (batch 256), got $NGPU"
    if [ -n "${SLURM_JOB_ID:-}" ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
        echo "requeueing $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue "$SLURM_JOB_ID"; exit 0
    fi
    exit 1 ;; esac
[ -f "$DATA/annotations.jsonl" ] || { echo "ERROR: no $DATA/annotations.jsonl"; exit 1; }
case "${CURVE_SCHED:-none}" in
    none)  SCHED="" ;;
    off|annot) P=${CURVE_SCHED}; SCHED='{"type":"per_group","groups":{"g03":{"phases":[[0,"'$P'"]]},"g05":{"phases":[[0,"'$P'"]]},"g10":{"phases":[[0,"'$P'"]]},"g20":{"phases":[[0,"'$P'"]]}}}' ;;
    file:*) F=${CURVE_SCHED#file:}; [ -f "$F" ] || { echo "ERROR: no schedule file $F"; exit 1; }; SCHED=$(cat "$F") ;;
    *) echo "ERROR: CURVE_SCHED must be off, annot, none or file:<path>"; exit 1 ;;
esac
if [ -z "$SCHED" ]; then SCHED_ARG=(); else SCHED_ARG=(--t_schedule="$SCHED"); fi
source ./gpu_preflight.sh && gpu_preflight

mkdir -p "$RUNDIR"
RESUME=""
STATE=$(ls -1 "$RUNDIR"/training-state-*.pt 2>/dev/null | sort -V | tail -1)
[ -n "$STATE" ] && RESUME="--resume=$STATE"
echo "=== curve $NAME | $(hostname) | $(date) ==="
echo "    data $DATA ($(wc -l < "$DATA/annotations.jsonl") annotations) | dropout $CURVE_DROPOUT | to ${MIMG} Mimg"
echo "    schedule: ${SCHED:-none} | LR warm-up ${CURVE_LR_RAMP:-100} kimg | seed ${CURVE_SEED:-0} | extra: ${CURVE_EXTRA:-} | ${RESUME:-fresh start}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Self-requeue before a partition time limit (submit with --requeue --signal=B:USR1@600); resumes from the newest dump.
# With sbatch --wrap, use --wrap "exec bash run_curve.sh ..." -- B:USR1 goes only to the batch shell, so a plain
# "bash run_curve.sh" leaves sh (no trap) as that shell and the job just dies at the limit.
# At the signal, training continues until the next state dump has been written (snapshot first, then state), and only
# then stops, so a stop loses no training; it gives up 2 min before the job's end time. A larger --signal lead (e.g.
# B:USR1@2700) lets a job whose limit was shrunk to fit an idle gap (--time-min) always reach one more dump.
on_limit() {
    local prev cur end sz
    prev=$(ls -1 "$RUNDIR"/training-state-*.pt 2>/dev/null | sort -V | tail -1)
    end=$(( $(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s) - 120 ))
    echo "time limit near: waiting for the state dump after ${prev:-none} (until $(date -d @$end +%T)), then requeueing $SLURM_JOB_ID"
    while kill -0 $TRAIN_PID 2>/dev/null && [ "$(date +%s)" -lt "$end" ]; do
        cur=$(ls -1 "$RUNDIR"/training-state-*.pt 2>/dev/null | sort -V | tail -1)
        if [ -n "$cur" ] && [ "$cur" != "$prev" ]; then
            sz=-1; while [ "$(stat -c %s "$cur")" != "$sz" ]; do sz=$(stat -c %s "$cur"); sleep 15; done
            echo "state dump $cur written"; break
        fi
        sleep 10
    done
    if ! kill -0 $TRAIN_PID 2>/dev/null; then wait $TRAIN_PID; rc=$?; echo "=== curve $NAME exit $rc | $(date) ==="; exit $rc; fi
    kill $TRAIN_PID 2>/dev/null; scontrol requeue "$SLURM_JOB_ID"; exit 0
}
trap on_limit USR1
python -m torch.distributed.run --standalone --nproc_per_node="$NGPU" train.py \
    --outdir="$RUNDIR" --nosubdir --data="$DATA" --expr_id="curve_${NAME}" \
    --cond=0 --arch=ddpmpp --precond=edm --cres=1,2,2,2 \
    --batch=256 --lr=2e-4 --lr_rampup_kimg="${CURVE_LR_RAMP:-100}" --ema=0.5 \
    --dropout="$CURVE_DROPOUT" --augment=0.15 --clip=1.0 --fp16=0 \
    --tick=64 --snap="${CURVE_SNAP:-8}" --dump=8 --ambient_target="${CURVE_AMBIENT:-floor}" \
    --corruption_probability=0.0 --noise_config=identity --s_max=4 \
    --cache=False --workers=8 --duration="$MIMG" --seed="${CURVE_SEED:-0}" \
    "${SCHED_ARG[@]}" $RESUME ${CURVE_EXTRA:-} &
TRAIN_PID=$!
wait $TRAIN_PID
rc=$?
echo "=== curve $NAME exit $rc | $(date) ==="
exit $rc

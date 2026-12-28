#!/bin/bash
# Final CelebA-1% / AFHQ runs with the corrected ambient loss (2026-12-27; run_curve.sh CURVE_AMBIENT=floor, the default):
# a low-quality image used above its noise floor is noised to the floor and the loss targets that noised image, as in
# the Ambient-o paper and our ImageNet code. Every run before this date used min(floor, 0) = plain loss on blurred images.
#   ambo  : Ambient-o (per-image classifier floors, --cls_ema_window=1 = no smoothing on the 64-point sigma grid), seeds
#           0-3 on both (user 2026-12-27: a 5th seed later, low priority: RR_SEEDS=4 bash reruns.sh ambo / ours ...), each trained to 1.8 T: snapshots <= T give the 1x row, all of them the 1.8x row
#           (our method's compute with 8 short runs at T/10).
#   ambo_then_clean : AFHQ Ambient-o until 75% of T, then the clean dogs only (seed 0), as par_afhq_T_ambo_then_clean.
#   ours  : the pick of shortfull.sh (SF_DIV=10) trained to T with all jumps proportional, same seeds.  (after the pick)
# Every 512-kimg snapshot is scored (FID-10k, seeds 0-9999) by 4 one-GPU jobs once training ends.
# Usage (Engaging login node; only writes scripts and calls sbatch): bash reruns.sh ambo | ours <celeba_i> <afhq_i>
set -u
B=${AMBIENT_BASE:-$(cd "$(dirname "$0")/../.." && pwd)}
REPO=$B/ambient-omni/pixel-diffusion; LOG=$B/train_logs/pareto; mkdir -p $LOG/scripts
X='--exclude=node[3209,4004,4007-4008,4600,5003-5005,5101,5103-5104,5106,5202-5204],node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5603,node5900-c1'
PART=${RR_PART:-mit_normal_gpu,mit_preemptable}     # ops/sloan_filler.sh (Mac) adds ou_sloan_gpu as our 12 slots free up
G1="$X -p $PART --gres=gpu:2 -c 16 --mem=96G -t 06:00:00"   # scoring: 2 GPUs (~18 min per snapshot)
G2="$X -p $PART --gres=gpu:2 -c 16 --mem=128G --requeue --signal=B:USR1@2700 -t 06:00:00"
cfg() {
  case $1 in
    celeba) T=15360; AMBO=celeba_c700_mix4_ambo15; SRC=celeba_c700_mix4_km15; SCHED=$B/generated/pareto/c700_schedules; DROP=0.05
            REF=$B/celeba70k_processed/train_clean_64; REF2=$B/celeba70k_processed/test_64; TAG=c700; SEEDS=${RR_SEEDS:-0 1 2 3} ;;
    afhq)   T=10240; AMBO=afhqdog_mix4_ambo15; SRC=afhqdog_mix4_km15; SCHED=$B/generated/pareto/schedules; DROP=0.25
            REF=$B/afhqdog_processed/train_clean_64; REF2=; TAG=afhq; SEEDS=${RR_SEEDS:-0 1 2 3} ;;
  esac
}
job() {  # $1 name, $2 data, $3 sched, $4 extra, $5 total kimg, $6 seed
  local n=$1 K=$5 p=$LOG/scripts/$1.sh e ks
  squeue -h -u $USER -n $n -o %i | grep -q . && { echo "$n queued"; return; }
  [ -f $B/generated/curve/$n/RUNS_ELSEWHERE ] && { echo "$n runs on another cluster ($(cat $B/generated/curve/$n/RUNS_ELSEWHERE))"; return; }
  [ -f $B/generated/curve/$n/k$(printf %06d $K).json ] && { echo "$n scored"; return; }
  e="export AMBIENT_BASE=$B CURVE_DATA=$2 CURVE_SCHED=$3 CURVE_EXTRA=$4 CURVE_DROPOUT=$DROP CURVE_MIMG=$(awk "BEGIN{print $K/1000}")"
  e="$e CURVE_LR_RAMP=100 CURVE_SEED=$6 CURVE_AMBIENT=floor CURVE_REF=$REF CURVE_REF2=$REF2 CURVE_MIND_REF2=0"
  e="$e CURVE_EVAL_RESUBMIT=0 CURVE_EVAL_NOWAIT=1 CURVE_EVAL_DEFER=0 CURVE_FINAL_KIMG=$K"
  for j in 0 1 2 3; do   # scoring scripts: every 4th 512-kimg snapshot each
    ks=$(seq $((512 * (j + 1))) 2048 $K | tr '\n' ' ')
    printf '#!/bin/bash\n%s CURVE_EVAL_KIMGS="%s"\nexec bash %s/run_curve_eval.sh %s\n' "$e" "$ks" "$REPO" "$n" > $LOG/scripts/ev${j}_$n.sh
  done
  cat > $p <<SH
#!/bin/bash
# $n (reruns.sh, corrected ambient loss): train to $K kimg (requeues at the 6-h limit), then hand scoring to 4 one-GPU jobs.
$e
bash $REPO/run_curve.sh $n & P=\$!
trap 'kill -USR1 \$P' USR1
wait \$P; rc=\$?; while kill -0 \$P 2>/dev/null; do wait \$P; rc=\$?; done
[ \$rc -eq 0 ] || exit \$rc
[ -f $B/train_outputs/curve/$n/network-snapshot-$(printf %06d $K).pkl ] || exit 0    # requeued: not trained yet
for j in 0 1 2 3; do sbatch $G1 -J ev\${j}_$n -o $LOG/ev\${j}_$n-%j.out --wrap "exec bash $LOG/scripts/ev\${j}_$n.sh"; done
SH
  echo "$n $(sbatch --parsable $G2 -J $n -o $LOG/$n-%j.out --wrap "exec bash $p")"
}
case ${1:-} in
  ambo)
    for ds in celeba afhq; do cfg $ds; K=$((T * 18 / 10))
      for s in $SEEDS; do job ${TAG}_ambofx_s$s $AMBO annot --cls_ema_window=1 $K $s; done
    done
    cfg afhq
    echo '{"type": "per_group", "groups": {"g03": {"phases": [[0, "annot"], [0.75, "off"]]}, "g05": {"phases": [[0, "annot"], [0.75, "off"]]}, "g10": {"phases": [[0, "annot"], [0.75, "off"]]}, "g20": {"phases": [[0, "annot"], [0.75, "off"]]}}}' > $LOG/scripts/ambo_then_clean.json
    job afhq_ambofx_then_clean_s0 $AMBO file:$LOG/scripts/ambo_then_clean.json --cls_ema_window=1 $T 0 ;;
  ours)
    for pair in "celeba ${2:?celeba pick index}" "afhq ${3:?afhq pick index}"; do set -- $pair; cfg $1
      for s in $SEEDS; do job ${TAG}_oursfx_s$2_seed$s $SRC file:$SCHED/s$2.json "" $T $s; done
    done ;;
  *) echo "usage: reruns.sh ambo | ours <celeba_i> <afhq_i>"; exit 2 ;;
esac

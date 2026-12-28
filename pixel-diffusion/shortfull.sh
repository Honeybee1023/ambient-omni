#!/bin/bash
# ImageNet's schedule-pick procedure on CelebA 1% and AFHQ (2026-12-27). As on ImageNet (latent-diffusion search runs):
#   - 8 designs: the first 8 schedules of each dataset's Sobol sequence (the same s00..s07 files as the earlier study);
#   - short runs at 1/D of T on the FULL data (the earlier study shrank the data with the length). D = SF_DIV (default 4):
#     EDM's pixel recipe keeps the LR constant, so a 1/10 run is only the start of a long run (Ambient-o at 1/10: FID 2.5x
#     (CelebA) / 4x (AFHQ) its final), while ImageNet's 1/10 runs, with their LR decay compressed, reached 1.44x;
#   - LR warm-up scaled by the same 1/D (ImageNet: rampup 10 -> 1 Mimg; EDM's pixel recipe has no LR decay);
#   - a snapshot every 128 kimg (D >= 8) or 256 kimg (longer short runs), FID-10k at every snapshot against the reference the paper reports
#     (CelebA: test split -> fid_ref2; AFHQ: clean training dogs -> fid_train);
#   - pick = lowest FID over all snapshots of all 8 runs; the pick then goes to T with all jumps proportional
#     (pareto_c700.py / pareto_afhq.py submit_full and seeds).
# Usage (Engaging login node, only writes job scripts and calls sbatch):  bash shortfull.sh submit [celeba|afhq]
#        bash shortfull.sh status   (best FID per run so far)
set -u
B=${AMBIENT_BASE:-$(cd "$(dirname "$0")/../.." && pwd)}
DIV=${SF_DIV:-4}
REPO=$B/ambient-omni/pixel-diffusion; LOG=$B/train_logs/pareto; mkdir -p $LOG/scripts
X='--exclude=node[3209,4004,4007-4008,4600,5003-5005,5101,5103-5104,5106,5202-5204],node5500-c1,node5501-c1,node5502-c1,node5600-c1,node5601-c1,node5602-c1,node5700-c1,node5701-c1,node5702-c1,node5800-c1,node5801-c1,node5802-c1,node5603,node5900-c1'
G1="$X -p ${SF_PART:-ou_sloan_gpu,mit_normal_gpu,mit_preemptable} --gres=gpu:2 -c 16 --mem=96G -t 06:00:00"   # scoring: 2 GPUs (~18 min per snapshot)
G2="$X -p ${SF_PART:-ou_sloan_gpu,mit_normal_gpu,mit_preemptable} --gres=gpu:2 -c 16 --mem=128G --requeue --signal=B:USR1@2700 -t 06:00:00"
cfg() {  # sets T SRC SCHED DROP REF REF2 KEY
  case $1 in
    celeba) T=15360; SRC=celeba_c700_mix4_km15; SCHED=$B/generated/pareto/c700_schedules; DROP=0.05
            REF=$B/celeba70k_processed/train_clean_64; REF2=$B/celeba70k_processed/test_64; KEY=fid_ref2 ;;
    afhq)   T=10240; SRC=afhqdog_mix4_km15; SCHED=$B/generated/pareto/schedules; DROP=0.25
            REF=$B/afhqdog_processed/train_clean_64; REF2=; KEY=fid_train ;;
  esac
  STEP=256; SNAP=4; [ $DIV -ge 8 ] && { STEP=128; SNAP=2; }
  L=$((T / DIV)); L=$((L / STEP * STEP)); KS=$(seq -s ' ' $STEP $STEP $L)
}
name() { case $1 in celeba) echo sf${DIV}_c700_s$2 ;; afhq) echo sf${DIV}_afhq_s$2 ;; esac; }
submit() {
  local ds=$1 i n e p ev
  cfg $ds
  for i in 00 01 02 03 04 05 06 07; do
    n=$(name $ds $i); p=$LOG/scripts/$n.sh
    [ -f $B/generated/curve/$n/k$(printf %06d $L).json ] && { echo "$n scored"; continue; }
    squeue -h -u $USER -n $n -o %i | grep -q . && { echo "$n queued"; continue; }
    [ -f $B/generated/curve/$n/RUNS_ELSEWHERE ] && { echo "$n runs on another cluster ($(cat $B/generated/curve/$n/RUNS_ELSEWHERE))"; continue; }
    [ -f $B/train_outputs/curve/$n/network-snapshot-$(printf %06d $L).pkl ] && { echo "$n trained (scoring: ev_$n)"; continue; }
    e="export AMBIENT_BASE=$B CURVE_DATA=$SRC CURVE_SCHED=file:$SCHED/s$i.json CURVE_DROPOUT=$DROP CURVE_MIMG=$(awk "BEGIN{print $L/1000}")"
    e="$e CURVE_LR_RAMP=$((100 / DIV)) CURVE_SNAP=$SNAP CURVE_SEED=0 CURVE_EXTRA= CURVE_REF=$REF CURVE_REF2=$REF2 CURVE_MIND_REF2=0"
    e="$e CURVE_EVAL_RESUBMIT=0 CURVE_EVAL_NOWAIT=1 CURVE_EVAL_DEFER=0 CURVE_FINAL_KIMG=$L CURVE_EVAL_KIMGS=\"$KS\""
    ev=$LOG/scripts/ev_$n.sh
    printf '#!/bin/bash\n%s\nbash %s/run_curve_eval.sh %s\n' "$e" "$REPO" "$n" > $ev
    cat > $p <<SH
#!/bin/bash
# $n: design s$i, ImageNet pick procedure (shortfull.sh). Train (requeues at the limit), then score every snapshot.
$e
bash $REPO/run_curve.sh $n & P=\$!
trap 'kill -USR1 \$P' USR1
wait \$P; rc=\$?; while kill -0 \$P 2>/dev/null; do wait \$P; rc=\$?; done
[ \$rc -eq 0 ] || exit \$rc
[ -f $B/train_outputs/curve/$n/network-snapshot-$(printf %06d $L).pkl ] || exit 0    # requeued: not trained yet
if [ \$SECONDS -gt 8000 ]; then   # under 3.8 h left (12 snapshots x ~18 min) in this 6-h job: score in a 2-GPU job of its own
  sbatch $G1 -J ev_$n -o $LOG/ev_$n-%j.out --wrap "exec bash $ev"; exit 0
fi
bash $ev
SH
    echo "$n $(sbatch --parsable $G2 -J $n -o $LOG/$n-%j.out --wrap "exec bash $p")"
  done
}
status() {
  local ds i n f
  for ds in celeba afhq; do cfg $ds; echo "--- $ds (pick key $KEY, L = $L kimg)"
    for i in 00 01 02 03 04 05 06 07; do n=$(name $ds $i)
      best=$(for f in $B/generated/curve/$n/k*.json; do [ -f $f ] || continue
        echo "$(grep -o "\"$KEY\": [0-9.]*" $f | awk '{printf "%.3f", $2}') $(basename $f .json)"; done | sort -n | head -1)
      echo "$n  best ${best:-none}  scored $(ls $B/generated/curve/$n/k*.json 2>/dev/null | wc -l)/$((L / STEP))"
    done; done
}
case ${1:-} in submit) for d in ${2:-celeba afhq}; do submit $d; done ;; status) status ;; *) echo "usage: shortfull.sh submit|status"; exit 2 ;; esac

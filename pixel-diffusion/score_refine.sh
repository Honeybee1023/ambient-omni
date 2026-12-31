#!/bin/bash
# Coarse-to-fine scoring of one run (score_plan.py): same selection rule as scoring every snapshot -- the reported
# snapshot is the lowest-FID one among all saved snapshots in each window -- with ~40% fewer snapshots scored
# (exact argmin on 79/79 fully scored past runs). Several workers (jobs / GPUs) can run this at once: each snapshot
# is claimed with a lock directory. Called by run_curve_eval.sh for runs listed in generated/curve/refine_runs.txt.
# Env: as run_curve_eval.sh (AMBIENT_BASE, CURVE_*). Windows: Ambient-o 1.8x runs -> T and the run length; others -> length.
set -u
NAME=${1:?usage: score_refine.sh <name>}
P="${AMBIENT_BASE}/ambient-omni/pixel-diffusion"; PY="${AMBIENT_BASE}/miniconda3/envs/ambient/bin/python"
OUT="${AMBIENT_BASE}/generated/curve/${NAME}"; RUNDIR="${AMBIENT_BASE}/train_outputs/curve/${NAME}"; mkdir -p "$OUT"
case $NAME in c700_*|*celeba*) KEY=fid_ref2; T=15360 ;; afhq_*|*afhq*) KEY=fid_train; T=10240 ;; *) echo "score_refine: unknown dataset for $NAME"; exit 1 ;; esac
L=${CURVE_FINAL_KIMG:?}; W=$L; case $NAME in *_ambofx_s*) [ "$L" -gt "$T" ] && W="$T,$L" ;; esac
echo "score_refine $NAME: key $KEY, windows $W"
while :; do
  plan=$("$PY" "$P/score_plan.py" --out "$OUT" --rundir "$RUNDIR" --key "$KEY" --windows "$W") || exit 1
  [ -z "$plan" ] && { echo "score_refine $NAME: done ($(ls "$OUT"/k[0-9]*.json 2>/dev/null | wc -l) snapshots scored)"; exit 0; }
  did=0
  for k in $plan; do
    lk="$OUT/.lock_$k"
    [ -d "$lk" ] && [ $(( $(date +%s) - $(stat -c %Y "$lk") )) -gt 10800 ] && rmdir "$lk" 2>/dev/null   # stale (> 3 h)
    mkdir "$lk" 2>/dev/null || continue
    CURVE_EVAL_INNER=1 CURVE_EVAL_KIMGS="$k" bash "$P/run_curve_eval.sh" "$NAME"; rmdir "$lk"; did=1; break
  done
  [ $did = 0 ] && sleep 120   # everything wanted is being scored by another worker: wait, then re-plan
done

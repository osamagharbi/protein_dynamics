#!/bin/bash
# ===========================================================================
#  submit_heldout.sh -- held-out evaluation of trained MAMBA-DSR runs (no training):
#    interpolation (midpoints between training frames), future prediction
#    (next 1-10 / 11-20 frames), and copy-nearest / copy-last reference baselines.
#
#     ./jeanzay/train/submit_heldout.sh                     # every finished seed-0 run
#     CASES="adk_dims ifabp_water" ./jeanzay/train/submit_heldout.sh
#     SEED=1 ./jeanzay/train/submit_heldout.sh              # runs trained with SEED=1 (_s1)
#     METHOD=dsr ./jeanzay/train/submit_heldout.sh          # every finished DSR baseline run
#     METHOD=dsr SEED=1 ./jeanzay/train/submit_heldout.sh   # DSR runs trained with SEED=1
#     MODE=hold_t ./jeanzay/train/submit_heldout.sh         # diagnostic: decoder time held at t=1
#     MODE=hold_z ./jeanzay/train/submit_heldout.sh         # diagnostic: Mamba latent held at t=1
#     MODE=hold_all ./jeanzay/train/submit_heldout.sh       # diagnostic: decoder time + latent held
#     MODE=lerp ./jeanzay/train/submit_heldout.sh           # ablation: interpolate Stage-A codes, no Stage B
#     METHOD=flow ./jeanzay/train/submit_heldout.sh         # MAMBA-Flow (every dataset of the finished flow run)
#     METHOD=flow SEED=1 ./jeanzay/train/submit_heldout.sh  # MAMBA-Flow trained with SEED=1
#     SMOKE=1 METHOD=flow ./jeanzay/train/submit_heldout.sh # 2 frames/split of the smoke run, dev QoS
#     DRY=1 ./jeanzay/train/submit_heldout.sh               # print the sbatch commands only
#  Already-finished evaluations are skipped (DONE marker), so re-running is cheap.
#  VARIANT=local METHOD=flow ./jeanzay/train/submit_heldout.sh  # Stage-1 variant run flow_vlocal
#  BLEND=1 METHOD=flow VARIANT=local ./jeanzay/train/submit_heldout.sh   # anchored MAMBA-Flow blends
#  BLEND=ctx METHOD=flow VARIANT=local ./jeanzay/train/submit_heldout.sh # control: same blend, no Stage 2
#     then: cd MAMBA-DSR && python eval_heldout.py --anchored-report --tag _vlocal
#  REDO=1 clears the DONE markers first (after an evaluator change; finished frames stay cached):
#     REDO=1 METHOD=flow ./jeanzay/train/submit_heldout.sh
#  Results:  cd MAMBA-DSR && python eval_heldout.py --report
# ===========================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
METHOD="${METHOD:-mamba}"; MODE="${MODE:-extrapolate}"
SEED="${SEED:-0}"; NCHAIN="${NCHAIN:-2}"; QOS="${QOS:-qos_gpu-t3}"; TIME="${TIME:-10:00:00}"
TAG=""; [ "$SEED" != 0 ] && TAG="_s$SEED"
if [ -n "${VARIANT:-}" ]; then TAG="${TAG}_v$VARIANT"; fi     # MAMBA-Flow Stage-1 variant run
if [ "$METHOD" = dsr ] || [ "$METHOD" = flow ]; then MODE=extrapolate; fi
BLEND="${BLEND:-0}"; [ "$BLEND" = 1 ] && BLEND=flow
case "$BLEND" in 0|flow|ctx) ;; *) echo "BLEND must be 1 (= flow) or ctx"; exit 1 ;; esac
if [ "$BLEND" != 0 ] && [ "$METHOD" != flow ]; then echo "BLEND needs METHOD=flow"; exit 1; fi
if [ "${SMOKE:-0}" = 1 ]; then TAG="${TAG}_smoke"; QOS=qos_gpu-dev; TIME=00:30:00; NCHAIN=1; export MAX_PER_SPLIT=2; fi
SUFFIX=""; [ "$MODE" != extrapolate ] && SUFFIX="_$MODE"
wall_min() { IFS=: read -r h m _ <<<"$1"; echo $(( 10#$h * 60 + 10#$m )); }

if [ -z "${CASES:-}" ] && [ "$METHOD" = flow ]; then   # every dataset of the finished flow run
  [ -e "$REPO/jeanzay/train/state/flow_all$TAG/DONE" ] || { echo "MAMBA-Flow run flow$TAG has not finished training"; exit 1; }
  CASES=$(cat "$REPO/MAMBA-DSR/exp/flow/flow$TAG/cases.txt")
fi
if [ -z "${CASES:-}" ]; then   # every run whose training finished (DONE marker)
  CASES=$(for d in "$REPO"/jeanzay/train/state/${METHOD}_*"$TAG"; do
            [ -e "$d/DONE" ] || continue
            n=$(basename "$d"); n=${n#${METHOD}_}
            [[ "$n" == *_smoke ]] && continue
            if [ -n "$TAG" ]; then if [[ "$n" == *"$TAG" ]]; then echo "${n%$TAG}"; fi
            else [[ "$n" =~ _s[0-9]+$ ]] || echo "$n"; fi
          done)
fi
[ -n "$CASES" ] || { echo "no finished training runs found"; exit 1; }

for CASE in $CASES; do
  if [ "$BLEND" = flow ]; then NAME="blend_${METHOD}_${CASE}${TAG}"
  elif [ "$BLEND" = ctx ]; then NAME="blendctx_${METHOD}_${CASE}${TAG}"
  elif [ "$METHOD" = dsr ] || [ "$METHOD" = flow ]; then NAME="heldout_${METHOD}_${CASE}${TAG}"
  else NAME="heldout_${CASE}${TAG}${SUFFIX}"; fi
  LOGDIR="$REPO/jeanzay/train/logs/$NAME"; mkdir -p "$LOGDIR"
  if [ "${REDO:-0}" = 1 ]; then rm -f "$REPO/jeanzay/train/state/$NAME/DONE"; fi   # rerun (cached frames are kept)
  DEP=""; IDS=()
  for ((i = 1; i <= NCHAIN; i++)); do
    CMD=(sbatch --parsable --job-name="$NAME" --qos="$QOS" --time="$TIME"
         ${CONSTRAINT:+--constraint=$CONSTRAINT} $DEP --output="$LOGDIR/%j.out"
         --export=ALL,CASE="$CASE",SEED="$SEED",TAG="$TAG",METHOD="$METHOD",MODE="$MODE",NAME="$NAME",REPO="$REPO",WALL_MIN="$(wall_min "$TIME")",MAX_PER_SPLIT="${MAX_PER_SPLIT:-0}",BLEND="$BLEND"
         "$HERE/heldout.slurm")
    if [ "${DRY:-0}" = 1 ]; then echo "${CMD[*]}"; JID="DRY$i"; else JID=$("${CMD[@]}"); fi
    IDS+=("$JID"); DEP="--dependency=afterany:$JID"
  done
  echo "[submit] $NAME: jobs ${IDS[*]}  logs -> jeanzay/train/logs/$NAME/"
done
echo "monitor: squeue -u \$USER   |   results: (cd $REPO/MAMBA-DSR && python eval_heldout.py --report)"

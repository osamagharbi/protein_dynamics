#!/bin/bash
# ===========================================================================
#  Surface-tube JEPA on Jean-Zay (run from a login node, after setup.sh)
#     ./jeanzay/sjepa/run.sh data       download (prepost) -> process (GPU) -> ESM-2 -> smoke test (dev QoS)
#     ./jeanzay/sjepa/run.sh tune       short health runs on all the data, chooses w_pred (no labels used)
#     ./jeanzay/sjepa/run.sh pretrain   the arms of ARMS for the seeds of SEEDS, then their probes
#     ./jeanzay/sjepa/run.sh status     what is done / running
#     ./jeanzay/sjepa/run.sh report     all results as text
#  ARMS="ptj vjepa" SEEDS="0 1 2" ./jeanzay/sjepa/run.sh pretrain      DRY=1 prints the sbatch lines
# ===========================================================================
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
[ -f "$HERE/env.sh" ] || { echo "run $HERE/setup.sh first"; exit 1; }
LOGS="$REPO/jeanzay/sjepa/logs"; mkdir -p "$LOGS"
ALL_ARMS="ptj vjepa block s2d ptj_static block_static ptj_shuffle mae"
GPU="--gres=gpu:1 --cpus-per-task=10"; N_DL="${N_DL:-4}"; N_PROC="${N_PROC:-2}"
sub() {   # sub NAME "SBATCH OPTIONS" "COMMAND"  -> job id
  local name=$1 opts=$2 cmd=$3
  if [ "${DRY:-0}" = 1 ]; then echo "sbatch --job-name=$name $opts :: $cmd" >&2; echo 0; return; fi
  CMD="$cmd" REPO="$REPO" sbatch --parsable --job-name="$name" --output="$LOGS/%x_%A_%a.out" --export=ALL $opts "$HERE/job.slurm"
}
ids() { local IFS=:; echo "$*"; }
case "${1:-}" in
data)
  LIM="${LIMIT:+--limit $LIMIT}"
  D=$(sub sj_download "--partition=prepost --cpus-per-task=2 --time=20:00:00 --array=0-$((N_DL - 1))" "python -m sjepa.prep download --index @INDEX@ --count $N_DL $LIM")
  W=$(sub sj_esmweights "--partition=prepost --cpus-per-task=2 --time=04:00:00" 'mkdir -p $ESM_WEIGHTS; for f in config.json tokenizer_config.json vocab.txt special_tokens_map.json model.safetensors; do [ -s $ESM_WEIGHTS/$f ] || { curl -sSfL --retry 3 -m 7200 https://huggingface.co/facebook/esm2_t33_650M_UR50D/resolve/main/$f -o $ESM_WEIGHTS/$f.part && mv $ESM_WEIGHTS/$f.part $ESM_WEIGHTS/$f; }; done; ls -la $ESM_WEIGHTS')
  P=$(sub sj_process "$GPU --qos=qos_gpu-t3 --time=06:00:00 --array=0-$((N_PROC - 1)) --dependency=afterany:$D" "python -m sjepa.prep process --index @INDEX@ --count $N_PROC $LIM --stop-after-minutes 340")
  E=$(sub sj_esm "$GPU --qos=qos_gpu-t3 --time=01:30:00 --dependency=afterany:$(ids $P $W)" 'python -m sjepa.prep finalize; python -m sjepa.esm --weights $ESM_WEIGHTS')
  S=$(sub sj_smoke "$GPU --qos=qos_gpu-dev --time=00:30:00 --dependency=afterok:$P" 'export SJEPA_RUNS=$SJEPA_RUNS/smoke SJEPA_RESULTS=$SJEPA_RESULTS/smoke; rm -rf $SJEPA_RUNS; for a in ptj vjepa block s2d mae; do python -m sjepa.train --arm $a --smoke --limit 40; done; python -m sjepa.train --arm ptj --seed 9 --steps 300 --limit 40; python -m sjepa.probe features --run ptj_s9; python -m sjepa.probe eval --run ptj_s9; echo SMOKE OK')
  echo "submitted: download $D, ESM weights $W, process $P, ESM $E, smoke $S   ->   ./jeanzay/sjepa/run.sh status" ;;
tune)
  L=()
  for a in ptj vjepa block s2d; do for w in 0.25 0.5 1.0; do
    L+=("$(sub "sj_tune_${a}_$w" "$GPU --qos=qos_gpu-t3 --time=02:00:00" "export SJEPA_RUNS=\$SJEPA_RUNS/tune; python -m sjepa.train --arm $a --w-pred $w --tag _w$w --steps 3000")"); done; done
  for a in ptj_pub vjepa_pub; do L+=("$(sub "sj_tune_$a" "$GPU --qos=qos_gpu-t3 --time=02:00:00" "export SJEPA_RUNS=\$SJEPA_RUNS/tune; python -m sjepa.train --arm $a --w-pred 1 --steps 3000")"); done
  sub sj_tune_choose "$GPU --qos=qos_gpu-t3 --time=00:10:00 --dependency=afterany:$(ids "${L[@]}")" "python -m sjepa.tune" >/dev/null
  echo "submitted ${#L[@]} tuning runs; then: ./jeanzay/sjepa/run.sh tuned" ;;
tuned)
  source "$HERE/env.sh" >/dev/null 2>&1; cd "$REPO/surface_jepa"; python -m sjepa.tune ;;
pretrain)
  source "$HERE/env.sh" >/dev/null 2>&1
  if [ "${DRY:-0}" != 1 ] && [ ! -f "$SJEPA_RUNS/tune.json" ]; then echo "no $SJEPA_RUNS/tune.json: run ./jeanzay/sjepa/run.sh tune first"; exit 1; fi
  for s in ${SEEDS:-0}; do
    T=""
    for a in ${ARMS:-$ALL_ARMS}; do
      J=$(sub "sj_${a}_s$s" "$GPU --qos=qos_gpu-t3 --time=20:00:00" "python -m sjepa.train --arm $a --seed $s --stop-after-minutes 1150")
      J2=$(sub "sj_${a}_s$s" "$GPU --qos=qos_gpu-t3 --time=20:00:00 --dependency=afterany:$J" "python -m sjepa.train --arm $a --seed $s --stop-after-minutes 1150")
      sub "sj_probe_${a}_s$s" "$GPU --qos=qos_gpu-t3 --time=06:00:00 --dependency=afterok:$J2" "python -m sjepa.probe features --run ${a}_s$s; python -m sjepa.probe eval --run ${a}_s$s --base esm; python -m sjepa.probe finetune --run ${a}_s$s" >/dev/null
      T="$T ${a}_s$s"
    done
    sub "sj_probe_random_s$s" "$GPU --qos=qos_gpu-t3 --time=06:00:00" "python -m sjepa.probe features --run random_s$s; python -m sjepa.probe eval --run random_s$s --base esm; python -m sjepa.probe finetune --run random_s$s" >/dev/null
    echo "submitted seed $s:$T random_s$s"
  done
  sub sj_probe_base "$GPU --qos=qos_gpu-t3 --time=03:00:00" "python -m sjepa.probe eval --run static; python -m sjepa.probe eval --run esm" >/dev/null ;;
status)
  source "$HERE/env.sh" >/dev/null 2>&1; echo "proteins: $(ls "$SJEPA_DATA/proteins" 2>/dev/null | wc -l) processed of 1078, $(ls "$SJEPA_DATA/raw" 2>/dev/null | grep -c zip || true) archives waiting; ESM-2 embeddings: $(ls "$SJEPA_DATA/esm" 2>/dev/null | wc -l)"
  echo "encoders: $(ls -d "$SJEPA_RUNS"/*/encoder.pth 2>/dev/null | sed 's#.*/\([^/]*\)/encoder.pth#\1#' | tr '\n' ' ')"; echo "results:  $(ls "$SJEPA_RESULTS"/*.json 2>/dev/null | xargs -rn1 basename | tr '\n' ' ')"
  squeue -u "$USER" -o "%.10i %.26j %.9T %.10M %.22R" | grep -E "JOBID|sj_" || true
  for f in $(ls -t "$LOGS"/*.out 2>/dev/null | head -6); do echo "-- $(basename "$f"): $(grep -vE '^$' "$f" | tail -1 | cut -c1-190)"; done
  grep -lE "Traceback|^FAILED" "$LOGS"/*.out 2>/dev/null | xargs -rn1 basename | sed 's/^/ERROR in /' | head ;;
report)
  source "$HERE/env.sh" >/dev/null 2>&1; cd "$REPO/surface_jepa"; mkdir -p results/text; python -m sjepa.report | tee results/text/report.txt ;;
*) sed -n 2,11p "$0" ;;
esac

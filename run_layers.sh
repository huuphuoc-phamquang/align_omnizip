#!/bin/bash
# Usage: CFG=configs/<x>.json bash run_layers.sh <gpu> [<gpu> ...]
# One GPU per method: give as many GPU ids as METHODS (5) so each runs alone.
cd "$(dirname "$0")"
CFG=${CFG:-configs/ws_7b_temporal.json}
PY=${PY:-/mnt/hdd/trung/anaconda3/envs/Phuoc_Omnizip/bin/python}
METHODS=(omnizip_35_0_tp15_rand omnizip_35_0_tpc15_k10_rand omnizip_35_0_tp15 omnizip_35_0_tpc15_k10)
GPUS=("$@")
[ ${#GPUS[@]} -eq 0 ] && { echo "give at least one GPU id"; exit 1; }
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }
mkdir -p logs
TAG=$(basename "$CFG" .json)
for g in "${!GPUS[@]}"; do
  mine=()
  for i in "${!METHODS[@]}"; do (( i % ${#GPUS[@]} == g )) && mine+=("${METHODS[$i]}"); done
  [ ${#mine[@]} -eq 0 ] && continue  # empty --methods would run ALL methods in svb_eval
  CUDA_VISIBLE_DEVICES=${GPUS[$g]} nohup $PY kaggle_eval/svb_eval.py --config $CFG \
    --methods "${mine[@]}" --shard 0 --num-shards 1 > logs/${TAG}_gpu${GPUS[$g]}.log 2>&1 &
  echo "GPU ${GPUS[$g]}: ${mine[*]}  -> logs/${TAG}_gpu${GPUS[$g]}.log"
done

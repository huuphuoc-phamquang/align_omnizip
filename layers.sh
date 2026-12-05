#!/bin/bash
# Usage: bash run_layers.sh <gpu> [<gpu> ...]
CFG=${CFG:-configs/vmme_7b.json}
METHODS=(omnizip_35)
GPUS=("$@")
[ ${#GPUS[@]} -eq 0 ] && { echo "give at least one GPU id"; exit 1; }
mkdir -p logs
for g in "${!GPUS[@]}"; do
  mine=()
  for i in "${!METHODS[@]}"; do (( i % ${#GPUS[@]} == g )) && mine+=("${METHODS[$i]}"); done
  CUDA_VISIBLE_DEVICES=${GPUS[$g]} nohup python kaggle_eval/svb_eval.py --config $CFG \
    --methods "${mine[@]}" --shard 0 --num-shards 1 > logs/layers_gpu${GPUS[$g]}.log 2>&1 &
  echo "GPU ${GPUS[$g]}: ${mine[*]}"
done
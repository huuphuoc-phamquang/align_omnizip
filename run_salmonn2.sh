#!/bin/bash
# Usage: bash run_salmonn2.sh <gpu> [<gpu> ...]
# video-SALMONN 2 captioning: splits METHODS across the given GPUs; each method runs whole on one card.
cd "$(dirname "$0")"
CFG=${CFG:-configs/salmonn2_7b_3b.json}
PY=${PY:-/mnt/hdd/trung/anaconda3/envs/Phuoc_Omnizip/bin/python}  # env python, so a missing `conda activate` can't pick base
METHODS=(omnizip_ours_7b_25 omnizip_ours_3b_35 omnizip_ours_3b_25)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # long videos: less fragmentation OOM
GPUS=("$@")
[ ${#GPUS[@]} -eq 0 ] && { echo "give at least one GPU id"; exit 1; }
[ -f "$CFG" ] || { echo "config not found: $CFG"; exit 1; }
mkdir -p logs
TAG=$(basename "$CFG" .json)
for g in "${!GPUS[@]}"; do
  mine=()
  for i in "${!METHODS[@]}"; do (( i % ${#GPUS[@]} == g )) && mine+=("${METHODS[$i]}"); done
  CUDA_VISIBLE_DEVICES=${GPUS[$g]} nohup $PY kaggle_eval/svb_eval.py --config $CFG \
    --methods "${mine[@]}" --shard 0 --num-shards 1 > logs/${TAG}_gpu${GPUS[$g]}.log 2>&1 &
  echo "GPU ${GPUS[$g]}: ${mine[*]}  -> logs/${TAG}_gpu${GPUS[$g]}.log"
done

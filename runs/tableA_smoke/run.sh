#!/bin/bash
# 表A 冒烟测试：与 go.sh 相同的命令行，只跑种子 0
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/unsupervised_TU
PY=/media/data/conda/dengxin/graphcl/bin/python
for pair in "MUTAG random2" "IMDB-BINARY random4"; do
  set -- $pair
  CUDA_VISIBLE_DEVICES=0 $PY gsimclr.py --DS $1 --lr 0.01 --local --num-gc-layers 3 --aug $2 --seed 0 \
    > ../runs/tableA_smoke/${1}_${2}_seed0.log 2>&1
  echo "$1 $2 EXIT=$?" >> ../runs/tableA_smoke/status.txt
done

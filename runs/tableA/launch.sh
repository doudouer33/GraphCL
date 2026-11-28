#!/bin/bash
# 表A 全量：每个数据集一个 tmux 窗口，原样调用 go.sh（5 个种子），stdout/stderr 写入 runs/tableA/<DS>_<AUG>.log
# aug 映射见 PORTING_NOTES §1.3 / §2 核对（2E/N）
ROOT=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL
ENVBIN=/media/data/conda/dengxin/graphcl/bin
tmux new-session -d -s tableA -n init "sleep 1"
for pair in "MUTAG random2" "NCI1 random2" "PROTEINS random2" "DD random2" \
            "COLLAB random4" "IMDB-BINARY random4" "REDDIT-BINARY random3" "REDDIT-MULTI-5K random3"; do
  set -- $pair
  tmux new-window -t tableA -n $1 "cd $ROOT/unsupervised_TU && export PATH=$ENVBIN:\$PATH OMP_NUM_THREADS=4 && date > $ROOT/runs/tableA/${1}_${2}.start && ./go.sh 0 $1 $2 > $ROOT/runs/tableA/${1}_${2}.log 2>&1; echo EXIT=\$? > $ROOT/runs/tableA/${1}_${2}.done; date >> $ROOT/runs/tableA/${1}_${2}.done"
done

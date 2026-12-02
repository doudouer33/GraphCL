#!/bin/bash
# 启动 / 恢复半监督 TU 任务队列（tmux 会话 semi_queue）。启动和恢复是同一条命令：
#   有 .done 的任务跳过；只有 .running 的任务（上次被停掉）先清理半成品再从头重跑。
# 额外参数原样传给 runner，例如 --retry-failed。
ROOT=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL
PY=/media/data/conda/dengxin/graphcl/bin/python
mkdir -p $ROOT/runs/semi_queue
if tmux has-session -t semi_queue 2>/dev/null; then
  echo "tmux 会话 semi_queue 已存在（队列可能还在跑）：先 bash tools/semi_queue_stop.sh"; exit 1
fi
tmux new-session -d -s semi_queue -c $ROOT "$PY -u $ROOT/tools/semi_queue.py run $* >> $ROOT/runs/semi_queue/queue.log 2>&1"
sleep 3
tail -n 5 $ROOT/runs/semi_queue/queue.log

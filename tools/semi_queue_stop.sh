#!/bin/bash
# 停止半监督 TU 任务队列：终止 runner 和所有正在跑的任务（整个进程组），保留 .running 标记，
# 下次 bash tools/semi_queue_start.sh 时这些任务会被清理并从头重跑。
ROOT=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL
Q=$ROOT/runs/semi_queue
if [ -f $Q/runner.pid ] && kill -0 $(cat $Q/runner.pid) 2>/dev/null; then
  RP=$(cat $Q/runner.pid)
  kill -TERM $RP
  for i in $(seq 30); do kill -0 $RP 2>/dev/null || break; sleep 1; done
  kill -0 $RP 2>/dev/null && { echo "runner $RP 30 s 未退出，SIGKILL"; kill -KILL $RP; }
fi
# 兜底：.running 里记录的进程组如果还活着（例如 runner 被 SIGKILL），一并结束
for f in $(find $ROOT/runs/tableB $ROOT/runs/fig1 $ROOT/runs/fig2 -maxdepth 2 -name .running 2>/dev/null); do
  d=$(dirname $f)
  [ -f $d/.done ] || [ -f $d/.failed ] && continue
  pg=$(grep '^pgid=' $f | cut -d= -f2)
  if [ -n "$pg" ] && kill -0 -- -$pg 2>/dev/null; then
    echo "结束残留进程组 $pg（$d）"; kill -TERM -- -$pg; sleep 3; kill -KILL -- -$pg 2>/dev/null
  fi
done
tmux kill-session -t semi_queue 2>/dev/null
echo "已停止。残留进程检查："
pgrep -af "semisupervised_TU/(pre-training/main.py|finetuning/main_cl.py)|tools/semi_queue.py run" || echo "  无"

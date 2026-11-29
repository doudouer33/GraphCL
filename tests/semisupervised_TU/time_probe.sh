#!/bin/bash
# 计时探针：在仓库的 semisupervised_TU/pre-training 下，对一个增强组合预训练 E 个 epoch（suffix 99），
# 用 stdout 每行时间戳计算每 epoch 秒数（跳过第 1 个 epoch）。注意 logs/*_cl_log 不带 suffix，loss 会追加进同名文件。
# 用法：time_probe.sh <DS> <aug1> <r1> <aug2> <r2> <E> <out.log>
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd)
PY=${PY:-/media/data/conda/dengxin/graphcl/bin/python}
cd "$REPO/semisupervised_TU/pre-training"
CUDA_VISIBLE_DEVICES=${GPU:-0} $PY -u -W ignore main.py --dataset $1 --aug1 $2 --aug_ratio1 $3 --aug2 $4 --aug_ratio2 $5 --lr 0.001 --suffix 99 --epochs $6 2>&1 \
  | while IFS= read -r l; do echo "$(date +%s.%N | cut -c1-14) $l"; done > $7
python3 - "$7" <<'PY'
import sys, re
ts = [float(l.split()[0]) for l in open(sys.argv[1]) if re.match(r'^\S+ \d+\.\d+$', l.strip())]
print('%s epochs=%d  s/epoch(第2个起)=%s' % (sys.argv[1].split('/')[-1], len(ts), ['%.1f' % (b - a) for a, b in zip(ts, ts[1:])]))
PY

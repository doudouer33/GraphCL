#!/bin/bash
# chem_dataset.zip 下载：服务器对本机忽快忽慢（~25KB/s 到 ~3MB/s），并行/分段无效。
# 单连接 curl -C - 断点续传，失败自动重试，直到长度等于 2513247210。
# 注意：同一时间只能有一个进程写这个文件。
URL=http://snap.stanford.edu/gnn-pretrain/data/chem_dataset.zip
F=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL/transferLearning_MoleculeNet_PPI/chem/chem_dataset.zip
TOTAL=2513247210
touch "$F"
until [ "$(stat -c %s "$F")" -ge "$TOTAL" ]; do
  echo "$(date '+%F %T') resume at $(stat -c %s "$F")"
  curl -sS -L -C - -o "$F" "$URL" || sleep 10
done
echo "$(date '+%F %T') SIZE=$(stat -c %s "$F") expected=$TOTAL"

#!/bin/bash
# 表C 预训练：原样执行 README 命令 `python pretrain_graphcl.py --aug1 random --aug2 random`（其余参数用默认：99 个有效 epoch、batch 256、lr 1e-3、seed 0、num_workers 8）
# 会覆盖 chem/models_graphcl/graphcl_{20,40,60,80}.pth（git 跟踪的官方文件）；官方备份在 chem/models_graphcl_official/（graphcl_80 sha256 cc8f685a…，启动前核对）。
# 不要 git add chem/models_graphcl/ 下的文件。
ROOT=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL
ENVBIN=/media/data/conda/dengxin/graphcl/bin
OUT=$ROOT/runs/tableC_pretrain
sha256sum $ROOT/transferLearning_MoleculeNet_PPI/chem/models_graphcl_official/graphcl_80.pth | grep -q '^cc8f685ace701ad7' || { echo "official backup sha mismatch"; exit 1; }
tmux new-session -d -s tableC_pretrain -n zinc "cd $ROOT/transferLearning_MoleculeNet_PPI/chem && export PATH=$ENVBIN:\$PATH OMP_NUM_THREADS=4 && date > $OUT/pretrain.start && python pretrain_graphcl.py --aug1 random --aug2 random > $OUT/pretrain.log 2>&1; echo EXIT=\$? > $OUT/pretrain.done; date >> $OUT/pretrain.done"

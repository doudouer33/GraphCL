#!/bin/bash
# 表C 微调：No Pre-Train 与官方 graphcl_80，8 个数据集。
# 每个 (方法, 数据集) 一个 tmux 窗口，内部循环与 chem/finetune.sh 完全相同：
#   for runseed in 0..9: python finetune.py [--input_model_file M] --split scaffold --runseed $runseed --gnn_type gin --dataset $DS --lr 1e-3 --epochs 100
# 与 finetune.sh 的区别（不改代码）：
#   1) 官方模型用备份 chem/models_graphcl_official/graphcl_80.pth（绝对路径）。预训练会在第 80 个 epoch 覆盖 chem/models_graphcl/graphcl_80.pth。
#   2) 工作目录为 runs/tableC_ft/<method>/<DS>/（其中 dataset → chem/dataset 软链）。finetune.py 把 result.log 追加写到当前目录，这样不同方法、数据集的结果不会混在一起。
#   3) No Pre-Train：不传 --input_model_file（默认 ''，从随机初始化开始训练）。
# 与官方 run.sh 一样，8 个数据集并行。
# 2026-11-28 22:58：按 PORTING_NOTES §4 第11条停掉了 hiv、muv 的 4 个窗口（表C 只做 6 个数据集）。如果重跑，先把下面列表里的 hiv、muv 去掉。
ROOT=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL
ENVBIN=/media/data/conda/dengxin/graphcl/bin
CHEM=$ROOT/transferLearning_MoleculeNet_PPI/chem
OFFICIAL=$CHEM/models_graphcl_official/graphcl_80.pth
sha256sum $OFFICIAL | grep -q '^cc8f685ace701ad7' || { echo "official backup sha mismatch"; exit 1; }
tmux new-session -d -s tableC_ft -n init "sleep 1"
for method in nopretrain graphcl80_official; do
  if [ $method = nopretrain ]; then MODEL_ARG=""; else MODEL_ARG="--input_model_file $OFFICIAL"; fi
  for DS in bace bbbp clintox hiv muv sider tox21 toxcast; do
    W=$ROOT/runs/tableC_ft/$method/$DS
    mkdir -p $W && ln -sfn $CHEM/dataset $W/dataset
    tmux new-window -t tableC_ft -n ${method:0:4}_$DS "cd $W && export PATH=$ENVBIN:\$PATH OMP_NUM_THREADS=4 && date > run.start && (for runseed in 0 1 2 3 4 5 6 7 8 9; do python $CHEM/finetune.py $MODEL_ARG --split scaffold --runseed \$runseed --gnn_type gin --dataset $DS --lr 1e-3 --epochs 100 || exit \$?; done) > run.log 2>&1; echo EXIT=\$? > run.done; date >> run.done"
  done
done

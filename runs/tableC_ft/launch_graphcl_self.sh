#!/bin/bash
# 表C 微调：自训 graphcl_80（chem/models_graphcl/graphcl_80.pth，11-29 07:57 由 ZINC 预训练写入），6 个数据集。
# 除模型文件和输出目录外，与 runs/tableC_ft/launch.sh 完全相同：
#   for runseed in 0..9: python finetune.py --input_model_file M --split scaffold --runseed $runseed --gnn_type gin --dataset $DS --lr 1e-3 --epochs 100
# 工作目录 runs/tableC_ft/graphcl_self/<DS>/（dataset → chem/dataset 软链），result.log 写在这里。
# hiv、muv 不跑（PORTING_NOTES §4 第11条）。
# 启动前检查：模型 sha256 必须是自训的 cd60ee5b…，且不能等于官方 cc8f685a…；sha256 同时写进每个目录的 model.sha256。
ROOT=/media/hnu/hnu2021/dengxin/luoyichen/GraphCL
ENVBIN=/media/data/conda/dengxin/graphcl/bin
CHEM=$ROOT/transferLearning_MoleculeNet_PPI/chem
SELF=$CHEM/models_graphcl/graphcl_80.pth
OFFICIAL=$CHEM/models_graphcl_official/graphcl_80.pth
SELF_SHA=$(sha256sum $SELF | cut -d' ' -f1)
OFF_SHA=$(sha256sum $OFFICIAL | cut -d' ' -f1)
[ "$SELF_SHA" != "$OFF_SHA" ] || { echo "self model == official model"; exit 1; }
[ "${SELF_SHA:0:16}" = cd60ee5bc90d3b12 ] || { echo "self model sha mismatch: $SELF_SHA"; exit 1; }
tmux has-session -t tableC_ft_self 2>/dev/null && { echo "tmux session tableC_ft_self already exists"; exit 1; }
tmux new-session -d -s tableC_ft_self -n init "sleep 1"
for DS in bace bbbp clintox sider tox21 toxcast; do
  W=$ROOT/runs/tableC_ft/graphcl_self/$DS
  [ -e $W/run.log ] && { echo "$W/run.log already exists"; exit 1; }
  mkdir -p $W && ln -sfn $CHEM/dataset $W/dataset
  echo "$SELF_SHA  $SELF" > $W/model.sha256
  tmux new-window -t tableC_ft_self -n self_$DS "cd $W && export PATH=$ENVBIN:\$PATH OMP_NUM_THREADS=4 && date > run.start && (for runseed in 0 1 2 3 4 5 6 7 8 9; do python $CHEM/finetune.py --input_model_file $SELF --split scaffold --runseed \$runseed --gnn_type gin --dataset $DS --lr 1e-3 --epochs 100 || exit \$?; done) > run.log 2>&1; echo EXIT=\$? > run.done; date >> run.done"
done

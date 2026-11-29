#!/bin/bash
# 在仓库代码上跑全部等价性测试，日志写到 runs/semiTU_tests/。先运行一次 setup_ref.sh。
# 第一次运行会在 semisupervised_TU/{pre-training,finetuning}/data 和 _ref/refdata 下处理 NCI1、COLLAB（COLLAB 每处约 2 分钟）。
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd); R=$HERE/_ref
PY="${PY:-/media/data/conda/dengxin/graphcl/bin/python} -W ignore"
PRE=$REPO/semisupervised_TU/pre-training; FT=$REPO/semisupervised_TU/finetuning
OUT=$REPO/runs/semiTU_tests; mkdir -p $OUT/views
cd $R
# 参考数据（原代码 + 1.1.0）
for D in NCI1 COLLAB; do
  $PY - $D $R/refdata $OUT/ref_$D.pt <<'PYREF'
import sys, os, time
sys.path.insert(0, os.getcwd()); import ref_env  # noqa
sys.path.insert(0, os.path.join(os.getcwd(), 'orig_pre'))
import torch
from datasets import get_dataset
ds_name, root, out = sys.argv[1:4]
ds = get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=root); d = ds.data
torch.save({'keys': sorted(d.keys), 'x': d.x, 'edge_index': d.edge_index, 'y': d.y, 'slices': dict(ds.slices),
            'len': len(ds), 'num_features': ds.num_features, 'num_classes': ds.num_classes}, out)
print('ref', ds_name, len(ds), tuple(d.x.shape))
PYREF
done 2>&1 | grep -v "None None\|Processing\|Done" > $OUT/build_ref.log
# 测试1
: > $OUT/check_data.log
for dir in $PRE $FT; do for D in NCI1 COLLAB; do
  (cd $dir && $PY $HERE/check_data.py . data $D $OUT/ref_$D.pt 2>&1 | grep -v "None None\|^Processing\|^Done" >> $OUT/check_data.log)
done; done
# 测试2
for dev in cpu cuda; do $PY $HERE/check_model.py $R $R/orig_pre $PRE $PRE/data $dev 2>&1 | grep -v "None None" > $OUT/check_model_$dev.log; done
# 测试3
$PY $HERE/check_kfold.py ref $R $R/orig_ft $R/refdata $OUT 2>&1 | grep -v "None None" > $OUT/check_kfold.log
$PY $HERE/check_kfold.py new $FT $FT/data $OUT 2>&1 | grep -v "None None" >> $OUT/check_kfold.log
# 测试4（去掉 clone 的对照版本从仓库代码临时生成到 _ref/noclone/）
rm -rf $R/noclone && cp -r $PRE $R/noclone && rm -rf $R/noclone/data $R/noclone/models $R/noclone/logs
sed -i 's/            data\[key\] = item\[s\].clone() if torch.is_tensor(item) else item\[s\]/            data[key] = item[s]/' $R/noclone/tu_dataset.py
grep -q "data\[key\] = item\[s\]$" $R/noclone/tu_dataset.py || { echo "noclone 版本生成失败"; exit 1; }
run_case () { D=$1; a1=$2; r1=$3; a2=$4; r2=$5; E=$6; tag=${D}_${a1}_${r1}_${a2}_${r2}
  $PY $HERE/check_pretrain_views.py ref $R/orig_pre $R/refdata $D $a1 $r1 $a2 $r2 $E $OUT/views/ref_$tag.pt $R
  $PY $HERE/check_pretrain_views.py new $PRE $PRE/data $D $a1 $r1 $a2 $r2 $E $OUT/views/new_$tag.pt
  $PY $HERE/check_pretrain_views.py new_noclone $R/noclone $PRE/data $D $a1 $r1 $a2 $r2 $E $OUT/views/noclone_$tag.pt
  $PY $HERE/compare_views.py $OUT/views/ref_$tag.pt $OUT/views/new_$tag.pt "[$tag] 移植后 vs 1.1.0"
  $PY $HERE/compare_views.py $OUT/views/ref_$tag.pt $OUT/views/noclone_$tag.pt "[$tag] 去掉clone vs 1.1.0"; }
{ run_case NCI1 maskN 0.2 maskN 0.2 3; run_case NCI1 random2 0.2 random2 0.2 2; run_case NCI1 none 0.2 permE 0.05 2
  run_case NCI1 dropN 0.2 subgraph 0.2 2; run_case COLLAB random4 0.2 random4 0.2 2; run_case COLLAB maskN 0.2 none 0.2 2; } 2>&1 | grep -v "None None" > $OUT/views.log
# 测试5（新增代码：表B Aug.）
$PY $HERE/check_aug_dataset.py $REPO/semisupervised_TU 2>&1 | grep -v "None None" > $OUT/check_aug_dataset.log
rm -f $OUT/views/*.pt $OUT/ref_*.pt $OUT/kfold_ref.pt
grep -h "^RESULT" $OUT/*.log

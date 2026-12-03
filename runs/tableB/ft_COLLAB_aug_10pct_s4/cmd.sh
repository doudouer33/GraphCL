#!/bin/bash
# tableB/ft_COLLAB_aug_10pct_s4
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/tableB/ft_COLLAB_aug_10pct_s4/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset COLLAB --semi_split 10 --suffix 4 --from_scratch --aug_train random4 --aug_train_ratio 0.2

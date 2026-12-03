#!/bin/bash
# tableB/ft_COLLAB_graphcl_10pct_s0
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/tableB/ft_COLLAB_graphcl_10pct_s0/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset COLLAB --aug1 random4 --aug_ratio1 0.2 --aug2 random4 --aug_ratio2 0.2 --semi_split 10 --suffix 0

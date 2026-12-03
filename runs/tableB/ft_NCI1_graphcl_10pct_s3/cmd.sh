#!/bin/bash
# tableB/ft_NCI1_graphcl_10pct_s3
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/tableB/ft_NCI1_graphcl_10pct_s3/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset NCI1 --aug1 random2 --aug_ratio1 0.2 --aug2 random2 --aug_ratio2 0.2 --semi_split 10 --suffix 3

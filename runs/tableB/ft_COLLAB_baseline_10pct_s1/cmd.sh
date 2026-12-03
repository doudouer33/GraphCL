#!/bin/bash
# tableB/ft_COLLAB_baseline_10pct_s1
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/tableB/ft_COLLAB_baseline_10pct_s1/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset COLLAB --semi_split 10 --suffix 1 --from_scratch

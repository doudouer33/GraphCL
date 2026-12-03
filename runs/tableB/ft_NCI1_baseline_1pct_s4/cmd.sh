#!/bin/bash
# tableB/ft_NCI1_baseline_1pct_s4
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/tableB/ft_NCI1_baseline_1pct_s4/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset NCI1 --semi_split 100 --suffix 4 --from_scratch

#!/bin/bash
# fig2/ft_COLLAB_none_permE0.05_s0_1pct
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/fig2/ft_COLLAB_none_permE0.05_s0_1pct/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset COLLAB --aug1 none --aug_ratio1 0.2 --aug2 permE --aug_ratio2 0.05 --semi_split 100 --suffix 0

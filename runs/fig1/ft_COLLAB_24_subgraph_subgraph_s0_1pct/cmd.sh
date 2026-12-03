#!/bin/bash
# fig1/ft_COLLAB_24_subgraph_subgraph_s0_1pct
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/fig1/ft_COLLAB_24_subgraph_subgraph_s0_1pct/work/finetuning
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/finetuning/main_cl.py --dataset COLLAB --aug1 subgraph --aug_ratio1 0.2 --aug2 subgraph --aug_ratio2 0.2 --semi_split 100 --suffix 0

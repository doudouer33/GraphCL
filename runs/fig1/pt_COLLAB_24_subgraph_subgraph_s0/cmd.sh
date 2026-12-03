#!/bin/bash
# fig1/pt_COLLAB_24_subgraph_subgraph_s0
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/fig1/pt_COLLAB_24_subgraph_subgraph_s0/work/pre-training
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/pre-training/main.py --dataset COLLAB --aug1 subgraph --aug_ratio1 0.2 --aug2 subgraph --aug_ratio2 0.2 --suffix 0

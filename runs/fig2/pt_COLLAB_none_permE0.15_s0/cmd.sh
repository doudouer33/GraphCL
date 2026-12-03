#!/bin/bash
# fig2/pt_COLLAB_none_permE0.15_s0
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/fig2/pt_COLLAB_none_permE0.15_s0/work/pre-training
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/pre-training/main.py --dataset COLLAB --aug1 none --aug_ratio1 0.2 --aug2 permE --aug_ratio2 0.15 --suffix 0

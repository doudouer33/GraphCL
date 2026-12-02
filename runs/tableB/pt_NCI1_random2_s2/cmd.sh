#!/bin/bash
# tableB/pt_NCI1_random2_s2
cd /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/runs/tableB/pt_NCI1_random2_s2/work/pre-training
exec /media/data/conda/dengxin/graphcl/bin/python -u /media/hnu/hnu2021/dengxin/luoyichen/GraphCL/semisupervised_TU/pre-training/main.py --dataset NCI1 --aug1 random2 --aug_ratio1 0.2 --aug2 random2 --aug_ratio2 0.2 --suffix 2

"""照搬 pretrain_graphcl.train() 的前几行构造两个 loader（不改原代码），比较前 K 个 batch 的两个视图是否相同（PORTING_NOTES §3 第8条）。
用法：python tests/chem/two_view_probe.py [K=16] [num_workers=8]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHEM = os.path.join(ROOT, 'transferLearning_MoleculeNet_PPI', 'chem')
sys.path.insert(0, CHEM)
import torch, numpy as np
from copy import deepcopy
from loader import MoleculeDataset_aug
from torch_geometric.data import DataLoader
K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
torch.manual_seed(0); np.random.seed(0)
dataset = MoleculeDataset_aug(os.path.join(CHEM, 'dataset', 'zinc_standard_agent'), dataset='zinc_standard_agent')
for epoch in range(2):
    dataset.aug = "none"
    dataset1 = dataset.shuffle()
    dataset2 = deepcopy(dataset1)
    dataset1.aug, dataset1.aug_ratio = 'random', 0.2
    dataset2.aug, dataset2.aug_ratio = 'random', 0.2
    l1 = DataLoader(dataset1, batch_size=256, num_workers=nw, shuffle=False)
    l2 = DataLoader(dataset2, batch_size=256, num_workers=nw, shuffle=False)
    same, n1, n2 = 0, [], []
    for k, (b1, b2) in enumerate(zip(l1, l2)):
        if k >= K: break
        s = b1.x.shape == b2.x.shape and b1.edge_index.shape == b2.edge_index.shape and torch.equal(b1.x, b2.x) and torch.equal(b1.edge_index, b2.edge_index)
        same += int(s); n1.append(b1.x.size(0)); n2.append(b2.x.size(0))
    print(f'num_workers={nw} epoch{epoch}: 前{K}个batch中两视图完全相同的个数 {same}; 视图1节点数 {n1[:5]} 视图2节点数 {n2[:5]}; 原图节点数(同序) {[int(dataset1.slices["x"][dataset1.indices()[j]+1]-dataset1.slices["x"][dataset1.indices()[j]]) for j in range(3)]}...')

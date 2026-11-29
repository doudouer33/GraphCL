# 新增代码（不属于移植，2026-11-30）：表B 的 "Aug." 方法——从零训练，只对有标签训练集做增强，不做对比。
# 论文只写了 "baseline and Aug. represents training from scratch without and with augmentations"，
# 没有给出 Aug. 的实现；下面是本项目的设计（PORTING_NOTES §4 第12条）：
#   - 增强函数 drop_nodes / subgraph / permute_edges / mask_nodes 直接从 ../pre-training/tu_dataset.py 加载，不复制；
#   - augment() 的分发逻辑逐字复制自 pre-training/tu_dataset.py 的 TUDatasetExt.get()（去掉用不到的 wdropN）；
#   - 每次取图都先 clone，与移植后 pre-training get() 的语义一致（mask_nodes 原地写不会改到原数据集）；
#   - 每次取图重新抽一次增强（所以每个 epoch 都不同），增强池与 GraphCL 相同，不含"不增强"；
#   - 只包训练集；验证集、测试集不增强。
# 等价性测试：tests/semisupervised_TU/check_aug_dataset.py
import os
import importlib.util

import numpy as np
import torch
from torch_geometric.data import Data

_PT_TU_DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              '..', 'pre-training', 'tu_dataset.py')
_spec = importlib.util.spec_from_file_location('pretraining_tu_dataset', _PT_TU_DATASET)
_pt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pt)
drop_nodes = _pt.drop_nodes
subgraph = _pt.subgraph
permute_edges = _pt.permute_edges
mask_nodes = _pt.mask_nodes


def augment(data, aug, aug_ratio):
    # ---- 以下逐字复制自 pre-training/tu_dataset.py TUDatasetExt.get()（self.aug / self.aug_ratio 换成参数）----
    if aug == 'dropN':
        data = drop_nodes(data, aug_ratio)
    elif aug == 'permE':
        data = permute_edges(data, aug_ratio)
    elif aug == 'subgraph':
        data = subgraph(data, aug_ratio)
    elif aug == 'maskN':
        data = mask_nodes(data, aug_ratio)
    elif aug == 'none':
        data = data
    elif aug == 'random4':
        ri = np.random.randint(4)
        if ri == 0:
            data = drop_nodes(data, aug_ratio)
        elif ri == 1:
            data = subgraph(data, aug_ratio)
        elif ri == 2:
            data = permute_edges(data, aug_ratio)
        elif ri == 3:
            data = mask_nodes(data, aug_ratio)
        else:
            print('sample augmentation error')
            assert False

    elif aug == 'random3':
        ri = np.random.randint(3)
        if ri == 0:
            data = drop_nodes(data, aug_ratio)
        elif ri == 1:
            data = subgraph(data, aug_ratio)
        elif ri == 2:
            data = permute_edges(data, aug_ratio)
        else:
            print('sample augmentation error')
            assert False

    elif aug == 'random2':
        ri = np.random.randint(2)
        if ri == 0:
            data = drop_nodes(data, aug_ratio)
        elif ri == 1:
            data = subgraph(data, aug_ratio)
        else:
            print('sample augmentation error')
            assert False

    else:
        print('augmentation error')
        assert False
    # ---- 复制结束 ----
    return data


class AugmentedDataset(torch.utils.data.Dataset):
    """包一个（训练）子集：第 i 个元素 = 子集第 i 个图的独立副本，再按 aug 抽一次增强。"""

    KEYS = ('x', 'edge_index', 'y')  # 与 pre-training get() 切出来的键相同（NCI1/COLLAB 都只有这三个）

    def __init__(self, subset, aug, aug_ratio):
        self.subset = subset
        self.aug = aug
        self.aug_ratio = aug_ratio

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        g = self.subset[idx]
        extra = [k for k in g.keys() if k not in self.KEYS and torch.is_tensor(g[k])]
        assert not extra, 'AugmentedDataset 只支持 x/edge_index/y，多出张量键: %s' % extra
        data = Data()
        for key in self.KEYS:
            data[key] = g[key].clone()
        return augment(data, self.aug, self.aug_ratio)

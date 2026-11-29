# 测试4：语义陷阱2（pre-training：dataset.shuffle() + mask_nodes 原地写）。
# 直接调用各版本 train_eval.train()（原函数，一行不改），传一个只记录输入的假模型，
# 记录每个 epoch、每个 batch 两个视图的 x / edge_index / batch 的摘要，以及每个 epoch 结束后原数据集 x 的摘要。
# 三个版本：ref = 原代码 + PyG 1.1.0；new = 移植后（get 里 clone）；new_noclone = 移植后但去掉 clone。
# 三者用相同的 torch / numpy 种子，随机数消耗顺序相同，所以应逐 batch 完全相同。
# 用法：python check_pretrain_views.py <mode> <code_dir> <data_root> <DS> <aug1> <r1> <aug2> <r2> <epochs> <out.pt> [ref_env_dir]
import sys, os, hashlib, warnings
warnings.filterwarnings('ignore')
mode, code_dir, root, ds_name, aug1, r1, aug2, r2, epochs, out = sys.argv[1:11]
r1, r2, epochs = float(r1), float(r2), int(epochs)
if mode == 'ref':
    sys.path.insert(0, sys.argv[11]); import ref_env  # noqa
sys.path.insert(0, code_dir)
import numpy as np, torch
from datasets import get_dataset
import train_eval

def h(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]

class Recorder(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.w = torch.nn.Parameter(torch.zeros(1)); self.rec = []
    def forward_cl(self, data):
        self.rec.append((h(data.x), h(data.edge_index), h(data.batch), int(data.x.size(0))))
        return self.w.expand(int(data.batch.max()) + 1, 1) * 1.0
    def loss_cl(self, a, b):
        return a.sum() + b.sum()

ds = get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=root)
base = ds._data if hasattr(ds, '_data') else ds.data
x0 = h(base.x)
torch.manual_seed(0); np.random.seed(0)
m = Recorder(); opt = torch.optim.Adam(m.parameters(), lr=0.001)
per_epoch, base_x = [], []
for ep in range(epochs):
    m.rec = []
    train_eval.train(m, opt, ds, torch.device('cpu'), 128, aug1, r1, aug2, r2)
    per_epoch.append(m.rec)
    base_x.append(h(base.x))
torch.save(dict(per_epoch=per_epoch, base_x=base_x, x0=x0), out)
print(mode, ds_name, aug1, r1, aug2, r2, 'epochs', epochs, 'batches/epoch(两视图)', [len(e) for e in per_epoch],
      '原数据集 x 是否被改动（每个 epoch 后）:', [bx != x0 for bx in base_x])

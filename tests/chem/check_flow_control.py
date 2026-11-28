"""对照实验：同一 GINConv 在对称（原分子图）与非对称图上切换 flow，证明 check_model.py 的比较能检出 flow 方向错误。
用法：python tests/chem/check_flow_control.py"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHEM = os.path.join(ROOT, 'transferLearning_MoleculeNet_PPI', 'chem')
sys.path.insert(0, CHEM)
import torch
from model import GINConv
from loader import MoleculeDataset
from torch_geometric.data import Batch
torch.manual_seed(0)
ds = MoleculeDataset(os.path.join(CHEM, 'dataset', 'bbbp'), dataset='bbbp')
b = Batch.from_data_list([ds[i] for i in range(64)])
h = torch.randn(b.x.size(0), 300)
keep = torch.rand(b.edge_index.size(1)) > 0.3
conv = GINConv(300).eval()
with torch.no_grad():
    for name, ei, ea in [('对称(原分子图)', b.edge_index, b.edge_attr), ('非对称(删30%有向边)', b.edge_index[:, keep], b.edge_attr[keep])]:
        conv.flow = 'target_to_source'; a = conv(h, ei, ea)
        conv.flow = 'source_to_target'; c = conv(h, ei, ea)
        print(name, 'max|t2s - s2t| =', (a - c).abs().max().item())

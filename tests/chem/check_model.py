"""用法：python tests/chem/check_model.py [ckpt]（默认 chem/models_graphcl_official/graphcl_80.pth）
对照 PyG 1.0.3 MessagePassing 语义（x_i=x[ei[0]], x_j=x[ei[1]], scatter 到 ei[0]，dim 0）手写参考实现，
与移植后的 model.py 逐层比较；并对官方 checkpoint 做 strict load。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHEM = os.path.join(ROOT, 'transferLearning_MoleculeNet_PPI', 'chem')
sys.path.insert(0, CHEM)
import torch, torch.nn.functional as F
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CHEM, 'models_graphcl_official', 'graphcl_80.pth')
from model import GNN, GINConv, GCNConv, GATConv, GraphSAGEConv
from loader import MoleculeDataset
from torch_scatter import scatter
from torch_geometric.data import Batch

torch.manual_seed(0)
ds = MoleculeDataset(os.path.join(CHEM, 'dataset', 'bbbp'), dataset='bbbp')
b = Batch.from_data_list([ds[i] for i in range(64)])
# 故意制造非对称图：去掉一部分有向边，使 flow 方向的差别可被检出
keep = torch.rand(b.edge_index.size(1)) > 0.3
ei, ea = b.edge_index[:, keep], b.edge_attr[keep]
N, D = b.x.size(0), 300
h = torch.randn(N, D)

def ref_inputs(conv, x):
    loop = torch.arange(N).unsqueeze(0).repeat(2, 1)
    e = torch.cat([ei, loop], 1)
    sl = torch.zeros(N, 2, dtype=ea.dtype); sl[:, 0] = 4
    a = torch.cat([ea, sl], 0)
    emb = conv.edge_embedding1(a[:, 0]) + conv.edge_embedding2(a[:, 1])
    return e, emb

def ref(conv, x, aggr):
    e, emb = ref_inputs(conv, x)
    if isinstance(conv, GINConv):
        m = x[e[1]] + emb
        return conv.mlp(scatter(m, e[0], 0, dim_size=N, reduce='sum'))
    if isinstance(conv, GCNConv):
        w = torch.ones(e.size(1)); deg = scatter(w, e[0], 0, dim_size=N, reduce='sum')
        d = deg.pow(-0.5); d[d == float('inf')] = 0
        norm = d[e[0]] * w * d[e[1]]
        xl = conv.linear(x)
        return scatter(norm.view(-1, 1) * (xl[e[1]] + emb), e[0], 0, dim_size=N, reduce='sum')
    if isinstance(conv, GraphSAGEConv):
        xl = conv.linear(x)
        return F.normalize(scatter(xl[e[1]] + emb, e[0], 0, dim_size=N, reduce='mean'), p=2, dim=-1)
    if isinstance(conv, GATConv):
        from torch_geometric.utils import softmax
        xl = conv.weight_linear(x).view(-1, conv.heads, conv.emb_dim)
        xi, xj = xl[e[0]], xl[e[1]] + emb.view(-1, conv.heads, conv.emb_dim)
        al = F.leaky_relu((torch.cat([xi, xj], -1) * conv.att).sum(-1), conv.negative_slope)
        al = softmax(al, e[0])
        out = scatter(xj * al.view(-1, conv.heads, 1), e[0], 0, dim_size=N, reduce='sum')
        return out.mean(1) + conv.bias

with torch.no_grad():
    for C, aggr in [(GINConv, 'add'), (GCNConv, 'add'), (GraphSAGEConv, 'mean'), (GATConv, 'add')]:
        conv = C(D).eval()
        new = conv(h, ei, ea)
        r = ref(conv, h, aggr)
        print(f'{C.__name__:14s} aggr_module={type(conv.aggr_module).__name__:16s} flow={conv.flow} '
              f'max|new-ref|={(new - r).abs().max().item():.3e} shape={tuple(new.shape)}')

# strict load 官方 checkpoint
sd = torch.load(CKPT, map_location='cpu')
print('ckpt', CKPT)
g = GNN(5, 300, JK='last', drop_ratio=0, gnn_type='gin')
own = g.state_dict()
print('ckpt keys', len(sd), 'model keys', len(own))
print('missing', sorted(set(own) - set(sd)), 'unexpected', sorted(set(sd) - set(own)))
bad = [(k, tuple(sd[k].shape), tuple(own[k].shape)) for k in sd if k in own and sd[k].shape != own[k].shape]
print('shape mismatch', bad)
res = g.load_state_dict(sd, strict=True)
print('strict load:', res)
for k, v in list(sd.items())[:3] + list(sd.items())[-3:]:
    print(' ', k, tuple(v.shape), v.dtype)
g.eval()
with torch.no_grad():
    out = g(b.x, b.edge_index, b.edge_attr)
print('forward ok', tuple(out.shape), 'finite', torch.isfinite(out).all().item())

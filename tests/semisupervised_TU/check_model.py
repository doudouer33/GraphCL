# 测试2：模型层。原代码 + PyG 1.1.0（tg110）与移植后代码 + PyG 2.6.1 在同一进程里，用相同权重、相同输入逐元素比较。
# 覆盖：GCNConv（add_self_loops 返回元组）、FeatureExpander（flow 关键字、norm 里的 add_self_loops、AK>0 时的 propagate）、
#       完整 ResGCN 的 forward / forward_cl / loss_cl / 反向梯度、预训练 state_dict 在微调模型上的 strict load。
# 用法：python check_model.py <ref_env_dir> <ref_code_dir> <port_code_dir> <port_data_root> <device>
import sys, os, importlib, warnings
warnings.filterwarnings('ignore')
ref_env_dir, ref_dir, port_dir, data_root, device = sys.argv[1:6]
sys.path.insert(0, ref_env_dir); import ref_env  # noqa
import torch
torch.use_deterministic_algorithms(False)
MODS = ['gcn_conv', 'feature_expansion', 'res_gcn']
def load(code_dir, keep):
    sys.path.insert(0, code_dir)
    mods = {m: importlib.import_module(m) for m in MODS}
    if not keep:  # 参考模块改名留在 sys.modules（tg110 不需要），新版模块保留原名（PyG 2.6 的 inspector 要按模块名查）
        for m in MODS: sys.modules['ref_' + m] = sys.modules.pop(m)
    sys.path.remove(code_dir)
    return mods
R = load(ref_dir, keep=False); P = load(port_dir, keep=True)
from tg110.data import Batch as RBatch, Data as RData
from torch_geometric.data import Batch as PBatch, Data as PData

ok = True
def report(name, a, b, tol=0.0):
    # CPU：要求逐元素完全相等（tol=0）。GPU：scatter 用原子加，本身不确定，按相对误差 max|new-ref|/max|ref| <= 1e-5 判定
    global ok
    d = (a - b).abs().max().item() if a.numel() else 0.0
    rel = d / max(b.abs().max().item(), 1e-30) if b.numel() else 0.0
    good = a.shape == b.shape and (d == 0.0 if tol == 0.0 else rel <= 1e-5)
    ok &= good
    print('  %-48s shape %-14s max|new-ref| = %.3e (rel %.1e) %s' % (name, tuple(a.shape), d, rel, '' if good else '<-- FAIL'))

dev = torch.device(device)
g = torch.Generator().manual_seed(0)
# --- 2a GCNConv：随机非对称图，含自环、重边、孤立节点 ---
print('[2a] GCNConv, device', dev)
N, E, C = 60, 400, 16
ei = torch.randint(0, N - 5, (2, E), generator=g)          # 最后 5 个节点孤立
ei = torch.cat([ei, torch.tensor([[3, 3, 7], [3, 9, 9]])], 1)  # 自环 + 重边
x = torch.randn(N, C, generator=g)
TOL = 0.0 if device == 'cpu' else 1e-5
ei_full = torch.cat([ei, torch.tensor([[0, 1, 2, 3, 4], [N - 5, N - 4, N - 3, N - 2, N - 1]])], 1)  # 每个节点都有入边
for edge_norm, eg, tag in [(True, ei, '含孤立尾节点'), (False, ei_full, '无孤立尾节点')]:
    rc = R['gcn_conv'].GCNConv(C, 8, edge_norm=edge_norm).to(dev)
    pc = P['gcn_conv'].GCNConv(C, 8, edge_norm=edge_norm).to(dev)
    pc.load_state_dict(rc.state_dict(), strict=True)
    xr = x.clone().to(dev).requires_grad_(); xp = x.clone().to(dev).requires_grad_()
    outr = rc(xr, eg.to(dev)); outp = pc(xp, eg.to(dev))
    noise = (rc(x.to(dev), eg.to(dev)) - outr).abs().max().item()
    report('GCNConv(edge_norm=%s,%s) forward' % (edge_norm, tag), outp, outr, TOL)
    print('    参考版自己重复一次的差 = %.3e（GPU scatter 原子加的非确定性）' % noise)
    outr.pow(2).sum().backward(); outp.pow(2).sum().backward()
    report('GCNConv(edge_norm=%s,%s) grad x' % (edge_norm, tag), xp.grad, xr.grad, TOL)
    report('GCNConv(edge_norm=%s,%s) grad weight' % (edge_norm, tag), pc.weight.grad, rc.weight.grad, TOL)
# 1.1.0 的 edge_norm=False 分支：不加自环，输出行数 = 最大目标下标+1（尾部无入边的节点被丢掉）；ResGCN 默认 edge_norm=True，不走这里
rc = R['gcn_conv'].GCNConv(C, 8, edge_norm=False); pc = P['gcn_conv'].GCNConv(C, 8, edge_norm=False); pc.load_state_dict(rc.state_dict())
print('  (记录) edge_norm=False 且尾部 5 个节点无入边：参考输出行数 %d，新版 %d（1.1.0 的旧行为；默认配置不走这个分支）'
      % (rc(x, ei).size(0), pc(x, ei).size(0)))
# 灵敏度对照：把新版 flow 改成 target_to_source，应当与参考不同
rc = R['gcn_conv'].GCNConv(C, 8).to(dev)
pc2 = P['gcn_conv'].GCNConv(C, 8); pc2.load_state_dict(rc.state_dict()); pc2.flow = 'target_to_source'
pc2 = pc2.to(dev)
d = (pc2(x.to(dev), ei.to(dev)) - rc(x.to(dev), ei.to(dev))).abs().max().item()
print('  (对照) 新版改成 target_to_source 时 max|diff| = %.3e（应明显 >0，说明测试能发现方向错误）' % d)
r_norm = R['gcn_conv'].GCNConv.norm(ei, N, None)
p_norm = P['gcn_conv'].GCNConv.norm(ei, N, None)
report('GCNConv.norm edge_index (含自环顺序)', p_norm[0].float(), r_norm[0].float())
report('GCNConv.norm 权重', p_norm[1], r_norm[1])

# --- 2b FeatureExpander：真实图 + 随机图，deg+odeg100（实际用的）和 AK=3（走 norm/propagate 的分支）---
print('[2b] FeatureExpander（CPU，pre_transform 本来就在 CPU 上跑）')
for kw in [dict(degree=True, onehot_maxdeg=100, AK=0), dict(degree=True, onehot_maxdeg=10, AK=3),
           dict(degree=False, onehot_maxdeg=None, AK=1)]:
    rfe = R['feature_expansion'].FeatureExpander(**kw); pfe = P['feature_expansion'].FeatureExpander(**kw)
    for tag, xx in [('x=None', None), ('x=rand', torch.randn(N, 3, generator=g))]:
        rd = RData(x=None if xx is None else xx.clone(), edge_index=ei[:, :E].clone())
        pd = PData(x=None if xx is None else xx.clone(), edge_index=ei[:, :E].clone(), num_nodes=N - 5 if xx is None else None)
        if xx is None:  # 1.1.0 无 x 时节点数由 edge_index 推出；新版给同样的节点数
            pd.num_nodes = rd.num_nodes
        report('FeatureExpander(%s) %s -> x' % (','.join('%s=%s' % kv for kv in kw.items()), tag),
               pfe.transform(pd).x, rfe.transform(rd).x)

# --- 2c 完整 ResGCN（预训练版，含 proj_head）：真实 batch ---
print('[2c] ResGCN（预训练版 res_gcn.py），真实数据 batch，device', dev)
sys.path.insert(0, os.path.join(port_dir)); from datasets import get_dataset  # 移植后的数据集（测试1 已证明与 1.1.0 相同）
for ds_name in ['NCI1', 'COLLAB']:
    ds = get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=data_root)
    graphs = [ds[i] for i in range(128)]
    pb = PBatch.from_data_list(graphs)
    rb = RBatch.from_data_list([RData(x=gg.x.clone(), edge_index=gg.edge_index.clone(), y=gg.y.clone()) for gg in graphs])
    report('%s Batch.x' % ds_name, pb.x, rb.x); report('%s Batch.edge_index' % ds_name, pb.edge_index.float(), rb.edge_index.float())
    report('%s Batch.batch' % ds_name, pb.batch.float(), rb.batch.float())
    torch.manual_seed(1)
    rm = R['res_gcn'].ResGCN(ds, 128, 1, 3, 2, gfn=False, collapse=False, residual=False, res_branch='BNConvReLU',
                             global_pool='sum', dropout=0, edge_norm=True).to(dev)
    pm = P['res_gcn'].ResGCN(ds, 128, 1, 3, 2, gfn=False, collapse=False, residual=False, res_branch='BNConvReLU',
                             global_pool='sum', dropout=0, edge_norm=True).to(dev)
    msg = pm.load_state_dict(rm.state_dict(), strict=True)
    print('  strict load 参考模型 state_dict -> 新模型:', msg, '键数', len(rm.state_dict()))
    rb, pb = rb.to(dev), pb.to(dev)
    for mode in ['train', 'eval']:
        getattr(rm, mode)(); getattr(pm, mode)()
        rm.zero_grad(); pm.zero_grad()
        r1, p1 = rm.forward_cl(rb), pm.forward_cl(pb)
        report('%s %s forward_cl' % (ds_name, mode), p1, r1, tol=TOL)
        r2, p2 = rm(rb), pm(pb)
        report('%s %s forward (log_softmax)' % (ds_name, mode), p2, r2, tol=TOL)
        lr_ = rm.loss_cl(r1, r1.flip(0)); lp_ = pm.loss_cl(p1, p1.flip(0))
        report('%s %s loss_cl' % (ds_name, mode), lp_.view(1), lr_.view(1), tol=TOL)
        if mode == 'train':
            (lr_ + r2.sum()).backward(); (lp_ + p2.sum()).backward()
            pairs = list(zip(pm.parameters(), rm.parameters()))
            nog = [(a.grad is None, b.grad is None) for a, b in pairs]
            assert all(x == y for x, y in nog), '两边无梯度的参数不一致'
            print('  %s 无梯度的参数个数（两边一致）: %d（conv_feat 是 gfn=True，bias 不参与计算）' % (ds_name, sum(x for x, _ in nog)))
            pairs = [(a, b) for a, b in pairs if a.grad is not None]
            gd = max((a.grad - b.grad).abs().max().item() for a, b in pairs)
            rel = max(((a.grad - b.grad).abs().max() / b.grad.abs().max().clamp_min(1e-30)).item() for a, b in pairs)
            good = gd == 0.0 if TOL == 0.0 else rel <= 1e-4; ok &= good
            print('  %-48s max over %d params = %.3e (max rel %.1e) %s' % ('%s grad 全部参数' % ds_name, len(pairs), gd, rel, '' if good else '<-- FAIL'))
print('RESULT check_model', device, 'PASS' if ok else 'FAIL')

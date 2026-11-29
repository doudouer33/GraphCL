# 测试1：数据处理。新版（移植后代码 + PyG 2.6.1）处理出的数据集与原代码 + PyG 1.1.0（tg110）逐元素比较。
# 用法：python check_data.py <code_dir(pre-training|finetuning)> <data_root> <DS> <ref.pt>
import sys, os, time, warnings
warnings.filterwarnings('ignore')
code_dir, root, ds_name, ref_path = sys.argv[1:5]
sys.path.insert(0, code_dir)
import torch
from datasets import get_dataset
t = time.time()
ds = get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=root)
print('[new] processed/loaded in %.1fs' % (time.time() - t))
ref = torch.load(ref_path)
d = ds._data
ok = True
def cmp(name, a, b):
    global ok
    same = (a.shape == b.shape) and a.dtype == b.dtype and torch.equal(a, b)
    ok &= same
    print('  %-22s new %-18s ref %-18s dtype %s/%s  equal=%s' % (name, tuple(a.shape), tuple(b.shape), a.dtype, b.dtype, same))
print('keys new', sorted(d.keys()), 'ref', ref['keys'])
cmp('x', d.x, ref['x']); cmp('edge_index', d.edge_index, ref['edge_index']); cmp('y', d.y, ref['y'])
for k in ref['slices']:
    cmp('slices[%s]' % k, ds.slices[k], ref['slices'][k])
print('  extra slice keys in new:', sorted(set(ds.slices) - set(ref['slices'])))
for name, a, b in [('len', len(ds), ref['len']), ('num_features', ds.num_features, ref['num_features']),
                   ('num_classes', ds.num_classes, ref['num_classes'])]:
    print('  %-22s new %s ref %s equal=%s' % (name, a, b, a == b)); ok &= (a == b)
# 逐图 get()：新版 get 与按 1.1.0 切片规则从参考张量切出来的结果比较（全部图）
bad = 0
for i in range(len(ds)):
    g = ds[i]
    s = ref['slices']
    rx = ref['x'][s['x'][i]:s['x'][i+1]]
    re_ = ref['edge_index'][:, s['edge_index'][i]:s['edge_index'][i+1]]
    ry = ref['y'][s['y'][i]:s['y'][i+1]]
    if not (torch.equal(g.x, rx) and torch.equal(g.edge_index, re_) and torch.equal(g.y, ry) and g.num_nodes == rx.size(0)):
        bad += 1
print('  per-graph get(): %d/%d graphs differ' % (bad, len(ds))); ok &= bad == 0
print('RESULT', ds_name, os.path.basename(code_dir.rstrip('/')), 'PASS' if ok else 'FAIL')

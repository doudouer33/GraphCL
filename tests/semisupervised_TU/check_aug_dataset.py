# 测试5：表B "Aug." 的增强实现（新增代码 finetuning/aug_dataset.py）与 pre-training 的 get() 输出一致。
# 对每种增强（dropN/permE/subgraph/maskN/random2/random3/random4，比例 0.2；另加 none 和 permE 0.05）：
#   A = pre-training 的 TUDatasetExt 取训练子集视图，设 .aug/.aug_ratio，按顺序取每个图（就是 GraphCL 预训练的取图路径）
#   B = finetuning 的数据集取同一子集，套 AugmentedDataset
#   两边先设相同的 numpy / torch 种子，连取 2 遍（模拟 2 个 epoch），逐图比较 x / edge_index / y 和键集合。
# 另外检查：分发代码与 pre-training get() 逐行一致（去掉 wdropN 和空行后）；取完后 finetuning 数据集（存储和缓存）没有被改动；
# 增强确实发生了（与原图不同的比例）；PyG DataLoader 能正常 collate 并且 len(loader.dataset) 正确。
# 用法：python check_aug_dataset.py <repo_semisupervised_TU_dir>
import sys, os, re, hashlib, inspect, warnings
warnings.filterwarnings('ignore')
semi = os.path.abspath(sys.argv[1])
PRE, FT = os.path.join(semi, 'pre-training'), os.path.join(semi, 'finetuning')
import importlib.util
import numpy as np, torch

def load_pkg(code_dir, names, prefix):
    """按目录加载同名模块（两个目录都有 datasets.py / tu_dataset.py），加载完改名保存。"""
    sys.path.insert(0, code_dir)
    mods = {n: importlib.import_module(n) for n in names}
    # 只改名两个目录内容不同的模块；feature_expansion / image_dataset 两目录逐字节相同，共用（PyG 2.6 的 inspector 要按原模块名查找）
    for n in ['datasets', 'tu_dataset', 'aug_dataset']:
        if n in sys.modules:
            sys.modules[prefix + n] = sys.modules.pop(n)
    sys.path.remove(code_dir)
    return mods

pre = load_pkg(PRE, ['datasets', 'tu_dataset'], 'pre_')
ft = load_pkg(FT, ['datasets', 'aug_dataset', 'train_eval'], 'ft_')
AugmentedDataset = ft['aug_dataset'].AugmentedDataset

ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print('  %-78s %s' % (name, 'OK' if cond else '<-- FAIL'))

# 0. 分发代码逐行对照
def body_lines(src, start, end):
    s = src[src.index(start):src.index(end)]
    lines = [l.rstrip() for l in s.split('\n') if l.strip()]
    return lines
src_pre = inspect.getsource(pre['tu_dataset'].TUDatasetExt.get)
pre_lines = body_lines(src_pre, "if self.aug == 'dropN':", "# print(data)")
# 去掉 wdropN 分支（2 行）并把 self.aug / self.aug_ratio 换成参数名
i = next(k for k, l in enumerate(pre_lines) if "'wdropN'" in l)
pre_lines = pre_lines[:i] + pre_lines[i + 2:]
pre_lines = [l.replace('self.aug_ratio', 'aug_ratio').replace('self.aug', 'aug').strip() for l in pre_lines]
src_aug = inspect.getsource(ft['aug_dataset'].augment)
aug_lines = [l.strip() for l in body_lines(src_aug, "if aug == 'dropN':", "# ---- 复制结束")]
check('augment() 分发代码与 pre-training get() 逐行一致（%d 行）' % len(aug_lines), pre_lines == aug_lines)
check('增强函数来自同一个源文件 pre-training/tu_dataset.py，字节码相同',
      ft['aug_dataset'].drop_nodes.__code__.co_code == pre['tu_dataset'].drop_nodes.__code__.co_code and
      os.path.realpath(inspect.getsourcefile(ft['aug_dataset'].mask_nodes)) == os.path.realpath(inspect.getsourcefile(pre['tu_dataset'].mask_nodes)))

def h(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()

for ds_name in ['NCI1', 'COLLAB']:
    print('[%s]' % ds_name)
    ds_pre = pre['datasets'].get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=os.path.join(PRE, 'data'))
    ds_ft = ft['datasets'].get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=os.path.join(FT, 'data'))
    for split in [100, 10]:
        tr, _, _ = ft['train_eval'].k_fold(ds_ft, 10, 'test_max', split)
        idx = tr[0]
        x_before, cache_before = h(ds_ft._data.x), None
        for aug, ratio in [('dropN', 0.2), ('permE', 0.2), ('subgraph', 0.2), ('maskN', 0.2), ('random2', 0.2),
                           ('random3', 0.2), ('random4', 0.2), ('none', 0.2), ('permE', 0.05)]:
            view = ds_pre[idx]; view.aug, view.aug_ratio = aug, ratio
            augds = AugmentedDataset(ds_ft[idx], aug, ratio)
            seq = {}
            for side, src in [('A', view), ('B', augds)]:
                np.random.seed(123); torch.manual_seed(123)
                seq[side] = [src[i] for _ in range(2) for i in range(len(src))]
            same = all(sorted(a.keys()) == sorted(b.keys()) and torch.equal(a.x, b.x) and
                       torch.equal(a.edge_index, b.edge_index) and torch.equal(a.y, b.y)
                       for a, b in zip(seq['A'], seq['B'])) and len(seq['A']) == len(seq['B'])
            orig = [ds_ft[int(i)] for i in idx]
            n = len(idx)
            changed = sum(not (torch.equal(b.x, orig[k % n].x) and torch.equal(b.edge_index, orig[k % n].edge_index))
                          for k, b in enumerate(seq['B']))
            ep_diff = sum(not (torch.equal(seq['B'][k].x, seq['B'][k + n].x) and
                               torch.equal(seq['B'][k].edge_index, seq['B'][k + n].edge_index)) for k in range(n))
            check('%s %d%% %-8s r=%-4s 2 遍共 %d 图与 pre-training get() 逐图相同；与原图不同 %d/%d；两遍之间不同 %d/%d'
                  % (ds_name, 100 // split, aug, ratio, 2 * n, changed, 2 * n, ep_diff, n), same)
        check('%s %d%% 取完所有增强后 finetuning 数据集存储 x 未被改动' % (ds_name, 100 // split), h(ds_ft._data.x) == x_before)
        check('%s %d%% finetuning 缓存中的图与存储一致' % (ds_name, 100 // split),
              all(torch.equal(ds_ft[int(i)].x, ds_ft._data.x[ds_ft.slices['x'][int(i)]:ds_ft.slices['x'][int(i) + 1]]) for i in idx))
        from torch_geometric.loader import DataLoader
        loader = DataLoader(AugmentedDataset(ds_ft[idx], 'random4', 0.2), 128, shuffle=True)
        nb = sum(int(b.num_graphs) for b in loader)
        check('%s %d%% DataLoader(AugmentedDataset) collate 正常，图数 %d，len(loader.dataset)=%d'
              % (ds_name, 100 // split, nb, len(loader.dataset)), nb == len(idx) == len(loader.dataset))
print('RESULT check_aug_dataset', 'PASS' if ok else 'FAIL')

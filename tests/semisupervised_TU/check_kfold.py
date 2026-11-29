# 测试3：语义陷阱1（finetuning/train_eval.py k_fold 里的 dataset[idx_train].data.y）。
# mode=ref ：原代码 orig_ft + PyG 1.1.0（tg110），导出 k_fold 的全部下标和每个子集的内容摘要
# mode=new ：移植后代码 + PyG 2.6.1，算同样的东西并与 ref 比较；另外演示"不改这一行"在 2.x 下的行为
# 用法：python check_kfold.py ref <ref_env_dir> <orig_ft_dir> <refdata_root> <out_dir>
#       python check_kfold.py new <port_ft_dir> <port_data_root> <out_dir>
import sys, os, hashlib, warnings
warnings.filterwarnings('ignore')
mode = sys.argv[1]
if mode == 'ref':
    sys.path.insert(0, sys.argv[2]); import ref_env  # noqa
    code_dir, root, out_dir = sys.argv[3:6]
else:
    code_dir, root, out_dir = sys.argv[2:5]
sys.path.insert(0, code_dir)
import torch
from datasets import get_dataset
from train_eval import k_fold

def digest(sub):
    h = hashlib.sha256()
    for i in range(len(sub)):
        g = sub[i]
        for t in (g.x, g.edge_index, g.y):
            h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]

res = {}
for ds_name in ['NCI1', 'COLLAB']:
    ds = get_dataset(ds_name, sparse=True, feat_str='deg+odeg100', root=root)
    for split in [10, 100]:
        tr, te, va = k_fold(ds, 10, 'test_max', split)
        key = (ds_name, split)
        res[key] = dict(train=[t.tolist() for t in tr], test=[t.tolist() for t in te], val=[t.tolist() for t in va],
                        train_digest=[digest(ds[t]) for t in tr], test_digest=[digest(ds[t]) for t in te])
        print(mode, ds_name, 'semi_split', split, '每折有标签训练图数', [len(t) for t in tr],
              '测试折大小', [len(t) for t in te])

if mode == 'ref':
    torch.save(res, os.path.join(out_dir, 'kfold_ref.pt'))
    sys.exit(0)

ref = torch.load(os.path.join(out_dir, 'kfold_ref.pt'))
ok = True
for key in res:
    for part in ['train', 'test', 'val', 'train_digest', 'test_digest']:
        same = res[key][part] == ref[key][part]
        ok &= same
        print('  %-8s semi_split=%-3d %-12s 10 折全部相同: %s' % (key[0], key[1], part, same))
    # 有标签子集的类别分布（逐折）
    y = get_dataset(key[0], sparse=True, feat_str='deg+odeg100', root=root)._data.y
    print('  %-8s semi_split=%-3d 第0折有标签子集类别计数 %s' % (key[0], key[1], torch.bincount(y[torch.tensor(res[key]['train'][0])]).tolist()))

# 对照：不改这一行（原写法 dataset[idx_train].data.y）在 2.x 下是什么行为
ds = get_dataset('NCI1', sparse=True, feat_str='deg+odeg100', root=root)
idx_train = torch.arange(100)
sub_y = ds[idx_train].data.y
print('  (对照) 2.x 中 dataset[idx_train].data.y 的长度 = %d（idx_train 长度 100；1.1.0 中是 100）' % len(sub_y))
from sklearn.model_selection import StratifiedKFold
try:
    next(StratifiedKFold(10, shuffle=True, random_state=12345).split(torch.zeros(100), sub_y))
    print('  (对照) 原写法没有报错')
except Exception as e:
    print('  (对照) 原写法在 2.x 下报错: %s: %s' % (type(e).__name__, str(e)[:120]))
print('RESULT check_kfold', 'PASS' if ok else 'FAIL')

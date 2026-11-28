"""把 chem_dataset.zip 自带的 processed_old/geometric_data_processed.pt（PyG 1.0.3 序列化）
转换为 PyG 2.x 可读的同名文件，放到 processed/，并原样复制 smiles.csv。不调用 rdkit，不改任何张量内容。

旧 Data 用桩类反序列化（只取 __dict__），丢弃值为 None 的属性（1.0.3 的 keys 本来就不含 None 属性），
其余张量与 slices 原样放进新 Data / dict，格式与 loader.py 在 PyG 2.x 下 process() 保存的 (data, slices) 相同。

用法：python tools/convert_chem_processed.py <dataset_dir> [<dataset_dir> ...]
      dataset_dir 例：transferLearning_MoleculeNet_PPI/chem/dataset/bbbp
"""
import os, sys, shutil, pickle, types, hashlib, torch
from torch_geometric.data import Data

class _OldData:
    def __setstate__(self, st):
        self.__dict__.update(st)

class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('torch_geometric'):
            return _OldData
        return super().find_class(mod, name)

_pm = types.ModuleType('_pm'); _pm.Unpickler = _U; _pm.load = pickle.load

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()

def convert(d):
    src = os.path.join(d, 'processed_old', 'geometric_data_processed.pt')
    dst_dir = os.path.join(d, 'processed')
    dst = os.path.join(dst_dir, 'geometric_data_processed.pt')
    if os.path.exists(dst):
        print('[skip] exists:', dst); return
    od, osl = torch.load(src, pickle_module=_pm, map_location='cpu', weights_only=False)
    attrs = {k: v for k, v in od.__dict__.items() if v is not None}
    assert set(attrs) == set(osl), (sorted(attrs), sorted(osl))
    assert all(torch.is_tensor(v) for v in attrs.values())
    data = Data(**attrs)
    slices = {k: osl[k] for k in attrs}
    os.makedirs(dst_dir, exist_ok=True)
    torch.save((data, slices), dst)
    shutil.copy2(os.path.join(d, 'processed_old', 'smiles.csv'), os.path.join(dst_dir, 'smiles.csv'))
    n = len(slices['x']) - 1
    print(f'{d}: {n} graphs, keys={sorted(attrs)}, dtypes={ {k: str(v.dtype) for k, v in attrs.items()} }, '
          f'src_sha256={sha256(src)[:12]}')

if __name__ == '__main__':
    for d in sys.argv[1:]:
        convert(d)

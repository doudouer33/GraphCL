"""检查 splitters.generate_scaffold 的兜底（PORTING_NOTES §2 chem/splitters.py 一行）：
1) 新 rdkit 能解析的分子：仓库 generate_scaffold 的结果与直接调用 MurckoScaffoldSmiles 完全一致；
2) 列出走兜底的分子、兜底骨架、以及该骨架与多少个其他分子共享（决定 scaffold 分组是否受影响）。
用法：python tests/chem/check_scaffold_fallback.py [dataset ...]（默认 8 个下游数据集；读 dataset/<DS>/processed/smiles.csv）"""
import os, sys, collections
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHEM = os.path.join(ROOT, 'transferLearning_MoleculeNet_PPI', 'chem')
sys.path.insert(0, CHEM)
from rdkit import RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from splitters import generate_scaffold
RDLogger.DisableLog('rdApp.*')
names = sys.argv[1:] or ['bbbp', 'tox21', 'toxcast', 'sider', 'clintox', 'muv', 'hiv', 'bace']
total_fb = 0
for name in names:
    smis = [l.rstrip('\n') for l in open(os.path.join(CHEM, 'dataset', name, 'processed', 'smiles.csv'))]
    std, fb, disagree = {}, [], []
    for i, s in enumerate(smis):
        try:
            std[i] = MurckoScaffold.MurckoScaffoldSmiles(smiles=s, includeChirality=True)
        except ValueError:
            fb.append(i); continue
        r = generate_scaffold(s, include_chirality=True)
        if r != std[i]:
            disagree.append((i, std[i], r))
    groups = collections.Counter(std.values())
    print(f'{name}: {len(smis)} smiles；原路径可算 {len(std)}，其中仓库 generate_scaffold 结果不同 {len(disagree)} {disagree[:3]}；走兜底 {len(fb)}')
    for i in fb:
        f = generate_scaffold(smis[i], include_chirality=True)
        print(f'    idx {i}: 兜底骨架 {f!r}；与其他分子共享该骨架的个数 {groups.get(f, 0)}')
    total_fb += len(fb)
print('走兜底的分子总数', total_fb)

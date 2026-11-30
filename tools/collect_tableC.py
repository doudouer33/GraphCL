"""把表C（chem 微调）的 result.log 整理进 results/tableC.csv。

只读 runs/tableC_ft/<method>/<DS>/result.log，不含训练代码。
- result.log 由 chem/finetune.py:216-218 追加写入，每个 runseed 一行：`<dataset> <runseed> <test ROC-AUC>`，
  值是**最后一个 epoch**（第 100 个）的 test ROC-AUC（`np.array(test_acc_list)[-1]`）
- 数值按日志原样字符串写入，不做四舍五入、不乘 100
- 只收 run.done 中 EXIT=0 的目录；没有 result.log 的目录（如按 §4 第11条停掉的 hiv/muv）跳过并打印提示
- 追加写入：已存在的 (dataset, method, seed, metric, log_path) 不重复写
- 新增方法目录时在 METHODS 里加一项

用法：python tools/collect_tableC.py
"""
import csv
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'tableC.csv')
COLS = ['dataset', 'method', 'aug1', 'aug2', 'aug_ratio', 'label_rate',
        'seed', 'metric', 'value', 'log_path']
METRIC = 'test_rocauc_last_epoch'
LINE_RE = re.compile(r'^(\S+) (\d+) (\S+)$')

# 目录名 → CSV 中的 method / 增强信息
METHODS = {
    # 不传 --input_model_file，从随机初始化开始微调
    'nopretrain': dict(method='No Pre-Train', aug1='NA', aug2='NA', aug_ratio='NA'),
    # 官方 checkpoint（models_graphcl_official/graphcl_80.pth）；README 预训练命令 --aug1 random --aug2 random，ratio 默认 0.2
    'graphcl80_official': dict(method='GraphCL (official graphcl_80)',
                               aug1='random', aug2='random', aug_ratio='0.2'),
    # 自训 checkpoint（models_graphcl/graphcl_80.pth，sha256 cd60ee5b…）；runs/tableC_pretrain/launch.sh，增强参数同上
    'graphcl_self': dict(method='GraphCL (self-trained graphcl_80)',
                         aug1='random', aug2='random', aug_ratio='0.2'),
}


def done_ok(d):
    p = os.path.join(d, 'run.done')
    if not os.path.exists(p):
        return False
    with open(p) as f:
        return f.readline().strip() == 'EXIT=0'


def parse(d, meta):
    path = os.path.join(d, 'result.log')
    ds_dir = os.path.basename(d)
    rows = []
    with open(path) as f:
        for i, line in enumerate(f, 1):
            line = line.rstrip('\n')
            if not line:
                continue
            m = LINE_RE.match(line)
            if not m:
                print(f'[warn] {os.path.relpath(path, ROOT)}:{i} 无法解析: {line!r}')
                continue
            ds, seed, val = m.groups()
            if ds != ds_dir:
                print(f'[warn] {os.path.relpath(path, ROOT)}:{i} 数据集名 {ds} 与目录 {ds_dir} 不一致')
            rows.append({'dataset': ds, **meta, 'label_rate': 'NA', 'seed': int(seed),
                         'metric': METRIC, 'value': val,
                         'log_path': os.path.relpath(path, ROOT)})
    seeds = sorted(r['seed'] for r in rows)
    if seeds != list(range(10)):
        print(f'[warn] {os.path.relpath(path, ROOT)}: runseed = {seeds}（应为 0–9 各一次）')
    return rows


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    key = lambda r: (r['dataset'], r['method'], str(r['seed']), r['metric'], r['log_path'])
    existing = set()
    if os.path.exists(OUT):
        with open(OUT, newline='') as f:
            existing = {key(r) for r in csv.DictReader(f)}
    new = []
    for d in sorted(glob.glob(os.path.join(ROOT, 'runs', 'tableC_ft', '*', '*'))):
        if not os.path.isdir(d):
            continue
        mdir = os.path.basename(os.path.dirname(d))
        rel = os.path.relpath(d, ROOT)
        if mdir not in METHODS:
            print(f'[skip] {rel}: 方法目录 {mdir} 不在 METHODS 中')
            continue
        if not os.path.exists(os.path.join(d, 'result.log')):
            print(f'[skip] {rel}: 没有 result.log')
            continue
        if not done_ok(d):
            print(f'[skip] {rel}: run.done 不存在或 EXIT≠0')
            continue
        new += [r for r in parse(d, METHODS[mdir]) if key(r) not in existing]
    write_header = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if write_header:
            w.writeheader()
        w.writerows(new)
    print(f'appended {len(new)} rows -> {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()

"""把表A（unsupervised_TU / go.sh）的原始日志整理进 results/tableA.csv。

只读 runs/tableA/<DS>_<AUG>.log，不含训练代码。
- 种子：由 go.sh（bash -ex）打印的 `+ python gsimclr.py ... --seed N` 行确定
- 每个种子在第 10、20 epoch 各打印一行 `<val_acc> <test_acc>`（evaluate_embedding 的 SVC 10 折结果）
- 数值按日志原样字符串写入，不做四舍五入
- 追加写入：已存在的 (dataset, method, aug2, seed, metric, log_path) 不重复写
- 未跑完的种子（缺 epoch 20 那一行）跳过并打印提示

用法：python tools/collect_tableA.py
"""
import csv
import glob
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'results', 'tableA.csv')
COLS = ['dataset', 'method', 'aug1', 'aug2', 'aug_ratio', 'label_rate',
        'seed', 'metric', 'value', 'log_path']
SEED_RE = re.compile(r'^\+ python gsimclr\.py .*--DS (\S+) .*--aug (\S+) --seed (\d+)')
ACC_RE = re.compile(r'^(0\.\d+|1\.0) (0\.\d+|1\.0)$')
EVAL_EPOCHS = [10, 20]  # gsimclr.py: epochs=20, log_interval=10


def parse(path):
    rows, cur, accs = [], None, []

    def flush():
        if cur is None:
            return
        ds, aug, seed = cur
        if len(accs) != len(EVAL_EPOCHS):
            print(f'[skip] {os.path.relpath(path, ROOT)} seed {seed}: '
                  f'{len(accs)}/{len(EVAL_EPOCHS)} evals (未跑完)')
            return
        for ep, (val, test) in zip(EVAL_EPOCHS, accs):
            for metric, v in [(f'svc_test_acc_ep{ep}', test), (f'svc_val_acc_ep{ep}', val)]:
                rows.append({
                    'dataset': ds, 'method': 'GraphCL',
                    'aug1': 'none',  # 视图1 为原图（aug.py get() 返回 data, data_aug）
                    'aug2': aug,
                    'aug_ratio': 'hardcoded',  # aug.py 写死：dnodes/pedges/mask 10%，subgraph 保留 20%
                    'label_rate': 'NA',  # 无监督 + SVC 10 折
                    'seed': seed, 'metric': metric, 'value': v,
                    'log_path': os.path.relpath(path, ROOT)})

    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            m = SEED_RE.match(line)
            if m:
                flush()
                cur, accs = (m.group(1), m.group(2), int(m.group(3))), []
                continue
            m = ACC_RE.match(line)
            if m and cur is not None:
                accs.append((m.group(1), m.group(2)))
    flush()
    return rows


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    key = lambda r: (r['dataset'], r['method'], r['aug2'], str(r['seed']), r['metric'], r['log_path'])
    existing = set()
    if os.path.exists(OUT):
        with open(OUT, newline='') as f:
            existing = {key(r) for r in csv.DictReader(f)}
    new = []
    for path in sorted(glob.glob(os.path.join(ROOT, 'runs', 'tableA', '*.log'))):
        new += [r for r in parse(path) if key(r) not in existing]
    write_header = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if write_header:
            w.writeheader()
        w.writerows(new)
    print(f'appended {len(new)} rows -> {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()

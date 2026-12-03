"""把表C ZINC 预训练（自训 GraphCL）每个 epoch 的 loss 整理进 results/tableC_pretrain_loss.csv，供 analysis.ipynb 画 loss 曲线。

只读 runs/tableC_pretrain/pretrain.log，不含训练代码。
- pretrain.log 由 chem/pretrain_graphcl.py:169-174 打印：每个 epoch 依次是 `====epoch N`、train_acc（原代码恒为 0.0）、train_loss
- 每个 epoch 一行：metric = `pretrain_loss_ep<NNN>`，value 按日志原样字符串
- 只在 pretrain.done 为 EXIT=0 时收集；追加写入、去重（与 collect_tableC.py 相同）
- 增强参数来自 runs/tableC_pretrain/launch.sh（`--aug1 random --aug2 random`，ratio 默认 0.2），seed 0

用法：python tools/collect_tableC_pretrain.py
"""
import csv
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, 'runs', 'tableC_pretrain', 'pretrain.log')
DONE = os.path.join(ROOT, 'runs', 'tableC_pretrain', 'pretrain.done')
OUT = os.path.join(ROOT, 'results', 'tableC_pretrain_loss.csv')
COLS = ['dataset', 'method', 'aug1', 'aug2', 'aug_ratio', 'label_rate',
        'seed', 'metric', 'value', 'log_path']
NUM = re.compile(r'^-?\d+(\.\d+)?([eE][-+]?\d+)?$')


def main():
    with open(DONE) as f:
        if f.readline().strip() != 'EXIT=0':
            print('[skip] pretrain.done 不是 EXIT=0'); return
    rows, epoch, nums = [], None, []

    def flush():
        if epoch is None:
            return
        if len(nums) != 2:
            print('[warn] epoch %d 有 %d 个数值行（应为 train_acc、train_loss 两个）' % (epoch, len(nums)))
            return
        rows.append(dict(dataset='zinc_standard_agent', method='GraphCL (self-trained)', aug1='random', aug2='random',
                         aug_ratio='0.2', label_rate='NA', seed=0, metric='pretrain_loss_ep%03d' % epoch,
                         value=nums[1], log_path=os.path.relpath(LOG, ROOT)))

    with open(LOG, errors='replace') as f:
        for line in f:
            line = line.strip()
            m = re.match(r'^====epoch (\d+)$', line)
            if m:
                flush()
                epoch, nums = int(m.group(1)), []
            elif epoch is not None and NUM.match(line):
                nums.append(line)
    flush()
    eps = [int(r['metric'][-3:]) for r in rows]
    if eps != list(range(1, len(eps) + 1)):
        print('[warn] epoch 不连续：%s' % eps)
    key = lambda r: tuple(str(r[c]) for c in COLS if c != 'value')
    existing = set()
    if os.path.exists(OUT):
        with open(OUT, newline='') as f:
            existing = {key(r) for r in csv.DictReader(f)}
    new = [r for r in rows if key(r) not in existing]
    write_header = not os.path.exists(OUT)
    with open(OUT, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if write_header:
            w.writeheader()
        w.writerows(new)
    print('epoch %d–%d，追加 %d 行 -> %s' % (eps[0], eps[-1], len(new), os.path.relpath(OUT, ROOT)))


if __name__ == '__main__':
    main()

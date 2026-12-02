"""把半监督 TU（表B / 图2 / 图1）的微调结果整理进 results/tableB.csv、results/fig2.csv、results/fig1.csv。

只读日志，不含训练代码，不碰正在跑的任务（只读有 .done 的任务目录，不写任何 runs/ 下的文件）。
任务目录由 tools/semi_queue.py 生成：runs/{tableB,fig2,fig1}/<任务名>/{cmd.sh, stdout.log, .done, work/}

取数来源（每个微调任务）：
- stdout.log 的 `mid-result: data=..., train_acc=XX.XX, test_acc=XX.XX ± X.XX, sec=...` 行
  （finetuning/main_cl.py:233-237 打印，百分数，2 位小数）→ metric
  `test_acc_mean_pct`、`test_acc_std_pct`、`train_acc_pct`，log_path = stdout.log
- 同一任务自己的 work/finetuning/logs/<cl|scratch...>_log_<split>（main_cl.py:222-230 写入，该文件只属于这一个任务，
  只有一行 `aug1 aug2: acc std`，小数、全精度）→ metric `test_acc_mean`、`test_acc_std`，log_path = 该文件。
  两者都是同一次 cross_validation_with_val_set 的返回值（test_max 选 epoch），脚本会检查四舍五入后一致。
- 只存原始数字（按日志原样字符串，不换算、不舍入）；热力图的 GraphCL − baseline 等差值在 analysis.ipynb 里算。
- 参数（数据集、增强、比例、标签率、suffix）从 cmd.sh 的实际命令行解析，不从任务名猜。
- 预训练任务（pt_*）没有准确率，不写入 CSV（loss 曲线在 work/pre-training/logs/ 下）。
- 未完成（没有 .done / 有 .failed / 正在跑 / 未开始）的任务跳过并打印提示。
- 追加写入、去重：已存在的 (dataset, method, aug1, aug2, aug_ratio, label_rate, seed, metric, log_path) 不重复写。

列：dataset, method, aug1, aug2, aug_ratio, label_rate, seed, metric, value, log_path
- method：表B 为 baseline / Aug. / GraphCL；图1、图2 为 GraphCL
- aug1/aug2/aug_ratio：GraphCL 为预训练两个视图的增强和比例（图2 的 aug_ratio = 视图B permE 的比例，视图A 是 none；
  表B 和图1 两个视图的比例都是 0.2）；Aug. 为 aug1 = 训练集增强池（random2/random4）、aug2 = NA、aug_ratio = --aug_train_ratio；
  baseline 三列都是 NA
- label_rate：--semi_split 100 → 1%，10 → 10%
- seed：--suffix

用法：python tools/collect_semi.py
"""
import csv
import glob
import hashlib
import os
import re
import shlex

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPS = {'tableB': 'tableB.csv', 'fig2': 'fig2.csv', 'fig1': 'fig1.csv'}
COLS = ['dataset', 'method', 'aug1', 'aug2', 'aug_ratio', 'label_rate',
        'seed', 'metric', 'value', 'log_path']
LABEL_RATE = {'100': '1%', '10': '10%'}
EXPECTED_FT = {'tableB': 60, 'fig2': 10, 'fig1': 50}   # 与 tools/semi_queue.py 的任务列表一致
MID_RE = re.compile(r'^mid-result: data=(\S+), model=\S+, feat=\S+, eval=\S+, '
                    r'train_acc=(\S+), test_acc=(\S+) ± (\S+), sec=\S+$')
LOGLINE_RE = re.compile(r'^(\S+) (\S+): (\S+) (\S+)$')


def rel(p):
    return os.path.relpath(p, ROOT)


def parse_cmd(d):
    """从 cmd.sh 的 exec 行取 main_cl.py 的参数。"""
    with open(os.path.join(d, 'cmd.sh')) as f:
        line = [l for l in f if l.startswith('exec ')][0]
    toks = shlex.split(line)
    script = toks[3]
    args, i = {}, 4
    while i < len(toks):
        if i + 1 < len(toks) and not toks[i + 1].startswith('--'):
            args[toks[i]] = toks[i + 1]
            i += 2
        else:
            args[toks[i]] = True
            i += 1
    return script, args


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def collect_task(d, exp):
    """返回 (rows, None) 或 (None, 跳过原因)。"""
    name = os.path.basename(d)
    if os.path.exists(os.path.join(d, '.failed')):
        return None, '有 .failed'
    if not os.path.exists(os.path.join(d, '.done')):
        return None, ('正在跑或被中断（有 .running、没有 .done）' if os.path.exists(os.path.join(d, '.running'))
                      else '未开始')
    with open(os.path.join(d, '.done')) as f:
        if f.readline().strip() != 'EXIT=0':
            return None, '.done 不是 EXIT=0'
    script, a = parse_cmd(d)
    assert script.endswith('finetuning/main_cl.py'), (d, script)
    ds, split, seed = a['--dataset'], a['--semi_split'], int(a['--suffix'])
    if a.get('--from_scratch'):
        if a.get('--aug_train', 'none') == 'none':
            meta = dict(method='baseline', aug1='NA', aug2='NA', aug_ratio='NA')
            logname = 'scratch_%s_log_%s' % (ds, split)
        else:
            meta = dict(method='Aug.', aug1=a['--aug_train'], aug2='NA', aug_ratio=a['--aug_train_ratio'])
            logname = 'scratch_%s_%s_%s_log_%s' % (a['--aug_train'], str(float(a['--aug_train_ratio'])), ds, split)
    else:
        r1, r2 = a['--aug_ratio1'], a['--aug_ratio2']
        if exp == 'fig2':
            ratio = r2     # 视图A 为 none，比例只对视图B（permE）有意义
        else:
            assert float(r1) == float(r2), (d, r1, r2)
            ratio = r2
        meta = dict(method='GraphCL', aug1=a['--aug1'], aug2=a['--aug2'], aug_ratio=ratio)
        logname = 'cl_%s_log_%s' % (ds, split)
        # GraphCL 微调：检查记录的 checkpoint sha256 与软链接指向的预训练 checkpoint 当前内容一致
        shaf = os.path.join(d, 'model.sha256')
        rec_sha, ck = open(shaf).read().split()
        if sha256(os.path.join(ROOT, ck)) != rec_sha:
            print('[warn] %s: model.sha256 与 %s 当前内容不一致' % (rel(d), ck))
    base = dict(dataset=ds, label_rate=LABEL_RATE[split], seed=seed, **meta)

    stdout = os.path.join(d, 'stdout.log')
    with open(stdout, errors='replace') as f:
        text = f.read()
    mids = [MID_RE.match(l) for l in text.splitlines() if l.startswith('mid-result:')]
    if len(mids) != 1 or mids[0] is None:
        return None, 'stdout.log 中 mid-result 行数为 %d 或无法解析' % len(mids)
    m = mids[0]
    if m.group(1) != ds:
        print('[warn] %s: mid-result 数据集 %s ≠ 命令行 %s' % (rel(d), m.group(1), ds))
    n_fold_end = len(re.findall(r'^\d\d/100: ', text, flags=re.M))
    if n_fold_end != 10:
        print('[warn] %s: stdout 中第 100 个 epoch 的 fold 行有 %d 个（应为 10）' % (rel(d), n_fold_end))
    rows = [dict(base, metric='train_acc_pct', value=m.group(2), log_path=rel(stdout)),
            dict(base, metric='test_acc_mean_pct', value=m.group(3), log_path=rel(stdout)),
            dict(base, metric='test_acc_std_pct', value=m.group(4), log_path=rel(stdout))]

    lp = os.path.join(d, 'work', 'finetuning', 'logs', logname)
    if not os.path.exists(lp):
        print('[warn] %s: 没有 %s，只记 stdout 的数字' % (rel(d), rel(lp)))
        return rows, None
    with open(lp) as f:
        lines = [l.rstrip('\n') for l in f if l.strip()]
    lm = LOGLINE_RE.match(lines[0]) if len(lines) == 1 else None
    if lm is None:
        print('[warn] %s: 应只有一行 `aug1 aug2: acc std`，实际 %d 行，只记 stdout 的数字' % (rel(lp), len(lines)))
        return rows, None
    acc, std = lm.group(3), lm.group(4)
    if '%.2f' % (float(acc) * 100) != m.group(3) or '%.2f' % (float(std) * 100) != m.group(4):
        print('[warn] %s: 全精度 %s ± %s 与 mid-result %s ± %s 舍入后不一致' % (rel(d), acc, std, m.group(3), m.group(4)))
    rows += [dict(base, metric='test_acc_mean', value=acc, log_path=rel(lp)),
             dict(base, metric='test_acc_std', value=std, log_path=rel(lp))]
    return rows, None


def main():
    key = lambda r: tuple(str(r[c]) for c in COLS if c != 'value')
    for exp, fname in EXPS.items():
        out = os.path.join(ROOT, 'results', fname)
        existing = set()
        if os.path.exists(out):
            with open(out, newline='') as f:
                existing = {key(r) for r in csv.DictReader(f)}
        new, n_ok, n_pt, skipped = [], 0, 0, []
        for d in sorted(glob.glob(os.path.join(ROOT, 'runs', exp, '*'))):
            name = os.path.basename(d)
            if name.startswith('pt_'):
                n_pt += 1
                continue
            if not name.startswith('ft_'):
                continue
            rows, why = collect_task(d, exp)
            if rows is None:
                skipped.append((name, why))
                continue
            n_ok += 1
            new += [r for r in rows if key(r) not in existing]
        for name, why in skipped:
            print('[skip] %s/%s: %s' % (exp, name, why))
        if new:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            write_header = not os.path.exists(out)
            with open(out, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=COLS)
                if write_header:
                    w.writeheader()
                w.writerows(new)
        n_absent = EXPECTED_FT[exp] - n_ok - len(skipped)
        print('%s: 微调任务共 %d 个：已完成 %d 个，跳过 %d 个，尚未开始（无目录）%d 个；预训练任务目录 %d 个不入表；追加 %d 行 -> %s'
              % (exp, EXPECTED_FT[exp], n_ok, len(skipped), n_absent, n_pt, len(new), rel(out)))


if __name__ == '__main__':
    main()

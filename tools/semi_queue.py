#!/usr/bin/env python
"""半监督 TU 最小范围（表B / 图2 / 图1）的任务队列。不改任何训练代码，只负责按顺序调用原入口。

用法（都在仓库根目录下）：
    python tools/semi_queue.py list      # 打印全部任务（按队列顺序）
    python tools/semi_queue.py status    # 各实验 done/running/failed/pending 计数 + 正在跑的任务
    python tools/semi_queue.py run [--retry-failed]   # 队列主循环（由 tools/semi_queue_start.sh 放进 tmux 里跑）
启动/恢复：bash tools/semi_queue_start.sh      停止：bash tools/semi_queue_stop.sh

每个任务一个目录 runs/<实验>/<任务名>/：
    cmd.sh       实际执行的命令
    stdout.log   该任务的 stdout+stderr（原代码的 logs 文件不记录 suffix/ratio，PORTING_NOTES §3 第15条）
    .running     开始时写（开始时间、pgid、命令）
    .done        正常结束时写（EXIT=0、结束时间、用时）
    .failed      出错时写（退出码、原因、stdout 最后 40 行）；队列继续跑下一个任务
    work/        该任务独立的工作目录：原代码写相对路径 logs/、models/，读 ../pre-training/models/。
                 每个任务在自己的 work/ 里运行，预训练 loss 日志、checkpoint、微调 logs 都只属于这一个任务，
                 并发任务之间不会共享/交错写同一个文件（原代码的这些文件名不含 suffix，见 §3 第15条；
                 图2 比例 0.2 与图1 (none, permE) 的 checkpoint 文件名也完全相同）。
状态规则：有 .done → 跳过；有 .running 无 .done/.failed（被中途停掉）→ 启动时删掉 work/、stdout.log 等半成品，从头重跑；
有 .failed → 默认不重跑（避免确定性错误反复失败），加 --retry-failed 才清理后重跑；依赖失败的任务记为 blocked，不运行。
闸门：除第一组（NCI1 GraphCL 预训练 s0 + 1% 微调 s0）外，其余任务要等 runs/semi_queue/gate_ok 存在才开始。
"""
import fcntl
import hashlib
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEMI = ROOT / 'semisupervised_TU'
RUNS = ROOT / 'runs'
QDIR = RUNS / 'semi_queue'
GATE = QDIR / 'gate_ok'
PY = '/media/data/conda/dengxin/graphcl/bin/python'
MAX_PAR = 2          # COLLAB 每个任务约 8.5 GB 显存，4090 24 GB
OMP_THREADS = 4      # 20 物理核 / 40 线程，其他用户常驻约 12 个满载进程；2 任务 × 4 线程
POLL = 10

AUG5 = ['none', 'dropN', 'permE', 'maskN', 'subgraph']   # finetuning/run.sh 的顺序
POOL = {'NCI1': 'random2', 'COLLAB': 'random4'}          # PORTING_NOTES §1.3 / §4 第2条
SPLIT_NAME = {100: '1pct', 10: '10pct'}


def ckpt_name(ds, a1, r1, a2, r2, s):
    # 与 pre-training/train_eval.py:149、finetuning/main_cl.py:71 的拼法相同（model_epoch=100、lr=0.001）
    return '%s_%s_%s_%s_%s_100_0.001_%d.pt' % (ds, a1, str(float(r1)), a2, str(float(r2)), s)


class Task:
    def __init__(self, tid, kind, argv, deps=(), gated=True, ckpt=None, pt=None):
        self.tid, self.kind, self.argv, self.deps, self.gated = tid, kind, argv, list(deps), gated
        self.ckpt = ckpt      # pt: 将写出的 _100_ checkpoint 名；ft(graphcl): 要加载的 checkpoint 名
        self.pt = pt          # ft(graphcl): 对应预训练任务的 tid
        self.dir = RUNS / tid

    def f(self, name):
        return self.dir / name


def pt_task(exp, ds, a1, r1, a2, r2, s, name, gated=True):
    argv = ['--dataset', ds, '--aug1', a1, '--aug_ratio1', r1, '--aug2', a2, '--aug_ratio2', r2, '--suffix', str(s)]
    return Task('%s/pt_%s' % (exp, name), 'pt', argv, gated=gated, ckpt=ckpt_name(ds, a1, r1, a2, r2, s))


def ft_graphcl(exp, pt, ds, a1, r1, a2, r2, split, s, name, gated=True):
    argv = ['--dataset', ds, '--aug1', a1, '--aug_ratio1', r1, '--aug2', a2, '--aug_ratio2', r2,
            '--semi_split', str(split), '--suffix', str(s)]
    return Task('%s/ft_%s' % (exp, name), 'ft', argv, deps=[pt.tid], gated=gated, ckpt=pt.ckpt, pt=pt.tid)


def ft_scratch(exp, ds, split, s, aug):
    argv = ['--dataset', ds, '--semi_split', str(split), '--suffix', str(s), '--from_scratch']
    if aug:
        argv += ['--aug_train', POOL[ds], '--aug_train_ratio', '0.2']
    name = '%s_%s_%s_s%d' % (ds, 'aug' if aug else 'baseline', SPLIT_NAME[split], s)
    return Task('%s/ft_%s' % (exp, name), 'ft', argv)


def build_tasks():
    T = []
    # ---- 闸门组：第一个 GraphCL 预训练 + 微调（检查通过后 touch runs/semi_queue/gate_ok） ----
    first_pt = pt_task('tableB', 'NCI1', 'random2', '0.2', 'random2', '0.2', 0, 'NCI1_random2_s0', gated=False)
    T += [first_pt, ft_graphcl('tableB', first_pt, 'NCI1', 'random2', '0.2', 'random2', '0.2', 100, 0,
                               'NCI1_graphcl_1pct_s0', gated=False)]
    # ---- 表B：NCI1、COLLAB × {1%,10%} × {baseline, Aug., GraphCL} × suffix 0–4 ----
    for ds in ['NCI1', 'COLLAB']:
        a = POOL[ds]
        for s in range(5):
            if ds == 'NCI1' and s == 0:
                pt = first_pt
            else:
                pt = pt_task('tableB', ds, a, '0.2', a, '0.2', s, '%s_%s_s%d' % (ds, a, s))
                T.append(pt)
            for split in [100, 10]:
                if not (ds == 'NCI1' and s == 0 and split == 100):
                    T.append(ft_graphcl('tableB', pt, ds, a, '0.2', a, '0.2', split, s,
                                        '%s_graphcl_%s_s%d' % (ds, SPLIT_NAME[split], s)))
            for split in [100, 10]:
                T.append(ft_scratch('tableB', ds, split, s, aug=False))
            for split in [100, 10]:
                T.append(ft_scratch('tableB', ds, split, s, aug=True))
    # ---- 图2：视图A none、视图B permE，比例 0/0.05/0.10/0.15/0.20，1% 标签，suffix 0 ----
    for ds in ['NCI1', 'COLLAB']:
        for r in ['0', '0.05', '0.1', '0.15', '0.2']:
            nm = '%s_none_permE%s_s0' % (ds, r)
            pt = pt_task('fig2', ds, 'none', '0.2', 'permE', r, 0, nm)
            T += [pt, ft_graphcl('fig2', pt, ds, 'none', '0.2', 'permE', r, 100, 0, nm + '_1pct')]
    # ---- 图1：25 种组合（finetuning/run.sh 参数 0–24：a1=aug[i%5], a2=aug[i//5]），比例 0.2，1%，suffix 0 ----
    for ds in ['NCI1', 'COLLAB']:
        for i in range(25):
            a1, a2 = AUG5[i % 5], AUG5[i // 5]
            nm = '%s_%02d_%s_%s_s0' % (ds, i, a1, a2)
            pt = pt_task('fig1', ds, a1, '0.2', a2, '0.2', 0, nm)
            T += [pt, ft_graphcl('fig1', pt, ds, a1, '0.2', a2, '0.2', 100, 0, nm + '_1pct')]
    ids = [t.tid for t in T]
    assert len(ids) == len(set(ids)), 'duplicate task id'
    return T


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def log(msg):
    print('[%s] %s' % (now(), msg), flush=True)


def state(t):
    if t.f('.done').exists():
        return 'done'
    if t.f('.failed').exists():
        return 'failed'
    if t.f('.running').exists():
        return 'running'
    return 'pending'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cleanup(t, why):
    """删掉任务留下的全部半成品：work/（checkpoint、预训练 loss 日志、微调 logs）、stdout.log、cmd.sh、标记文件。"""
    assert t.dir.resolve().parent.parent == RUNS.resolve() and t.dir.name.startswith(('pt_', 'ft_')), t.dir
    removed = []
    work = t.f('work')
    if work.exists():
        for p in sorted(work.rglob('*')):
            if p.is_file() or p.is_symlink():
                removed.append('%s(%d B)' % (p.relative_to(t.dir), p.lstat().st_size))
        shutil.rmtree(work)
    for name in ['stdout.log', 'cmd.sh', 'model.sha256', '.running', '.failed']:
        p = t.f(name)
        if p.exists() or p.is_symlink():
            removed.append('%s(%d B)' % (name, p.lstat().st_size))
            p.unlink()
    log('CLEAN %s（%s）删除：%s' % (t.tid, why, ', '.join(removed) if removed else '无'))


def prepare(t, tasks_by_id):
    t.dir.mkdir(parents=True, exist_ok=True)
    work = t.f('work')
    if t.kind == 'pt':
        cwd = work / 'pre-training'
        (cwd / 'logs').mkdir(parents=True)
        (cwd / 'models').mkdir()
        (cwd / 'data').symlink_to(SEMI / 'pre-training' / 'data')
        script = SEMI / 'pre-training' / 'main.py'
    else:
        cwd = work / 'finetuning'
        (cwd / 'logs').mkdir(parents=True)
        (cwd / 'data').symlink_to(SEMI / 'finetuning' / 'data')
        script = SEMI / 'finetuning' / 'main_cl.py'
        if t.pt is not None:   # GraphCL 微调：main_cl.py 读 ../pre-training/models/<ckpt>
            src = tasks_by_id[t.pt].f('work') / 'pre-training' / 'models' / t.ckpt
            assert src.is_file(), src
            (work / 'pre-training' / 'models').mkdir(parents=True)
            (work / 'pre-training' / 'models' / t.ckpt).symlink_to(src)
            t.f('model.sha256').write_text('%s  %s\n' % (sha256(src), src.relative_to(ROOT)))
    cmd = 'cd %s\nexec %s -u %s %s\n' % (cwd, PY, script, ' '.join(t.argv))
    t.f('cmd.sh').write_text('#!/bin/bash\n# %s\n%s' % (t.tid, cmd))
    return cwd


def launch(t, tasks_by_id):
    prepare(t, tasks_by_id)
    env = dict(os.environ, OMP_NUM_THREADS=str(OMP_THREADS), MKL_NUM_THREADS=str(OMP_THREADS),
               CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1')
    out = open(t.f('stdout.log'), 'w')
    p = subprocess.Popen(['bash', str(t.f('cmd.sh'))], stdout=out, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    out.close()
    t.f('.running').write_text('start=%s\npid=%d\npgid=%d\nOMP_NUM_THREADS=%d\ncmd=%s\n' % (
        now(), p.pid, p.pid, OMP_THREADS, ' '.join(t.argv)))
    log('START %s pid=%d' % (t.tid, p.pid))
    return p, time.time()


def finish(t, rc, t0):
    text = t.f('stdout.log').read_text(errors='replace')
    reason = None
    if rc != 0:
        reason = '退出码 %d' % rc
    elif t.kind == 'pt':
        if 'finish run' not in text:
            reason = 'stdout 中没有 "finish run"'
        elif not (t.f('work') / 'pre-training' / 'models' / t.ckpt).is_file():
            reason = '没有写出 checkpoint %s' % t.ckpt
    elif 'mid-result' not in text:
        reason = 'stdout 中没有 "mid-result" 行'
    el = time.time() - t0
    if reason is None:
        t.f('.done').write_text('EXIT=0\nend=%s\nelapsed_s=%.0f\n' % (now(), el))
        log('DONE  %s（%.1f min）' % (t.tid, el / 60))
    else:
        tail = '\n'.join(text.splitlines()[-40:])
        t.f('.failed').write_text('EXIT=%d\nend=%s\nelapsed_s=%.0f\nreason=%s\n---- stdout 最后 40 行 ----\n%s\n'
                                  % (rc, now(), el, reason, tail))
        log('FAIL  %s：%s（%.1f min），详见 %s' % (t.tid, reason, el / 60, t.f('.failed').relative_to(ROOT)))


def kill_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def run(retry_failed):
    QDIR.mkdir(parents=True, exist_ok=True)
    lockf = open(QDIR / 'runner.lock', 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log('已有一个队列进程在运行（runner.lock 被占用），退出')
        sys.exit(1)
    (QDIR / 'runner.pid').write_text('%d\n' % os.getpid())

    tasks = build_tasks()
    by_id = {t.tid: t for t in tasks}
    log('==== 队列启动 pid=%d，共 %d 个任务，MAX_PAR=%d，OMP_NUM_THREADS=%d ====' % (
        os.getpid(), len(tasks), MAX_PAR, OMP_THREADS))
    n_done = 0
    for t in tasks:
        st = state(t)
        if st == 'done':
            n_done += 1
        elif st == 'running':
            cleanup(t, '上次被中途停掉：有 .running、没有 .done')
        elif st == 'failed' and retry_failed:
            cleanup(t, '--retry-failed')
        elif st == 'pending' and t.dir.exists() and any(t.dir.iterdir()):
            cleanup(t, '没有任何标记但目录非空')
    log('已完成（跳过）%d 个，待跑 %d 个' % (n_done, sum(state(t) == 'pending' for t in tasks)))

    running = {}   # tid -> (Popen, t0)
    stopping = {'flag': False}

    def on_signal(signum, frame):
        stopping['flag'] = True
        log('收到信号 %d：停止全部正在跑的任务（保留 .running，下次启动时清理重跑）' % signum)
        for tid, (p, _) in running.items():
            kill_group(p.pid, signal.SIGTERM)
        deadline = time.time() + 15
        for tid, (p, _) in running.items():
            try:
                p.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                kill_group(p.pid, signal.SIGKILL)
                p.wait()
            log('STOP  %s（已终止，保留 .running）' % tid)
        sys.exit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGHUP, on_signal)

    waiting_gate_logged = False
    while not stopping['flag']:
        for tid in list(running):
            p, t0 = running[tid]
            rc = p.poll()
            if rc is not None:
                del running[tid]
                finish(by_id[tid], rc, t0)
        pending, blocked = [], []
        for t in tasks:
            if t.tid in running or state(t) != 'pending':
                continue
            dst = [state(by_id[d]) for d in t.deps]
            if 'failed' in dst or any(d in blocked for d in t.deps):
                blocked.append(t.tid)
            else:
                pending.append(t)
        gate_open = GATE.exists()
        while len(running) < MAX_PAR:
            nxt = None
            for t in pending:
                if t.tid in running:
                    continue
                if t.gated and not gate_open:
                    continue
                if all(state(by_id[d]) == 'done' for d in t.deps):
                    nxt = t
                    break
            if nxt is None:
                break
            try:
                running[nxt.tid] = launch(nxt, by_id)
            except Exception as e:   # 准备工作目录出错（如 checkpoint 缺失）：记 .failed，继续下一个
                nxt.dir.mkdir(parents=True, exist_ok=True)
                nxt.f('.failed').write_text('EXIT=-1\nend=%s\nreason=启动前出错：%r\n' % (now(), e))
                log('FAIL  %s：启动前出错 %r' % (nxt.tid, e))
                pending.remove(nxt)
        if not running:
            if not pending:
                log('==== 队列结束：done %d，failed %d，blocked %d ====' % (
                    sum(state(t) == 'done' for t in tasks), sum(state(t) == 'failed' for t in tasks), len(blocked)))
                if blocked:
                    log('blocked（依赖失败）：' + ', '.join(blocked))
                break
            if not gate_open and not waiting_gate_logged:
                log('闸门组已跑完，等待 %s（检查第一个 GraphCL 预训练+微调日志后创建）' % GATE.relative_to(ROOT))
                waiting_gate_logged = True
        time.sleep(POLL)


def status():
    tasks = build_tasks()
    from collections import Counter, OrderedDict
    c = OrderedDict()
    for t in tasks:
        exp = t.tid.split('/')[0]
        c.setdefault(exp, Counter())[state(t)] += 1
    for exp, cnt in c.items():
        print('%-7s total=%3d  done=%3d  running=%d  failed=%d  pending=%3d' % (
            exp, sum(cnt.values()), cnt['done'], cnt['running'], cnt['failed'], cnt['pending']))
    print('gate_ok:', GATE.exists())
    pidf = QDIR / 'runner.pid'
    alive = False
    if pidf.exists():
        pid = int(pidf.read_text())
        alive = Path('/proc/%d' % pid).exists()
        print('runner pid %d alive=%s' % (pid, alive))
    for t in tasks:
        if state(t) == 'running':
            start = [l for l in t.f('.running').read_text().splitlines() if l.startswith('start=')][0][6:]
            last = ''
            if t.f('stdout.log').exists():
                lines = t.f('stdout.log').read_text(errors='replace').strip().splitlines()
                last = lines[-1][:100] if lines else ''
            print('  running%s %s since %s | %s' % ('' if alive else '(runner 已停：残留，下次启动清理)', t.tid, start, last))
        elif state(t) == 'failed':
            print('  FAILED %s' % t.tid)


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if cmd == 'run':
        run('--retry-failed' in sys.argv)
    elif cmd == 'status':
        status()
    elif cmd == 'list':
        for i, t in enumerate(build_tasks()):
            print('%3d %-48s %s deps=%s %s' % (i, t.tid, 'gated' if t.gated else 'FIRST', t.deps, ' '.join(t.argv)))
    else:
        sys.exit('unknown command ' + cmd)

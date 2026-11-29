# 比较 check_pretrain_views.py 的输出：python compare_views.py ref.pt new.pt [label]
import sys, torch
a, b = torch.load(sys.argv[1]), torch.load(sys.argv[2]); label = sys.argv[3] if len(sys.argv) > 3 else ''
ok = len(a['per_epoch']) == len(b['per_epoch'])
for ep, (ea, eb) in enumerate(zip(a['per_epoch'], b['per_epoch'])):
    nd = sum(x != y for x, y in zip(ea, eb)) + abs(len(ea) - len(eb))
    first = next((i for i, (x, y) in enumerate(zip(ea, eb)) if x != y), None)
    ok &= nd == 0
    print('  %s epoch %d: %d 个视图-batch，不同 %d 个%s' % (label, ep + 1, len(ea), nd, '' if first is None else '（第一个不同在第 %d 个）' % first))
print('  %s 原数据集 x 改动：ref %s / 对比方 %s' % (label, [x != a['x0'] for x in a['base_x']], [x != b['x0'] for x in b['base_x']]))
print('RESULT', label, 'IDENTICAL' if ok else 'DIFFERENT')

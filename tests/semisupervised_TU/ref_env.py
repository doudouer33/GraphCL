# 让 tg110（PyG 1.1.0 源码，包名改为 tg110）在 torch 2.5 环境里可导入；
# torch_cluster / torch_spline_conv 只是导入时需要，GraphCL 路径不用，给桩模块。
import os, sys, warnings
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_here, 'stubs'))
sys.path.insert(0, _here)
warnings.filterwarnings('ignore')
# [参考环境垫片] Python 3.10 去掉了 collections.Iterable 等别名（1.1.0 的 dataset.py 用到）
import collections, collections.abc
for _n in ('Iterable', 'Mapping', 'Sequence'):
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))

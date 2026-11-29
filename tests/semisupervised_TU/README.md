# semisupervised_TU 移植等价性测试

参考实现 = **原代码一行不改** + **PyG 1.1.0 源码**（`pip download torch_geometric==1.1.0`，包名改成 `tg110`，
只在 import 时用桩模块代替 torch_cluster / torch_spline_conv / plyfile / rdflib，
另加两处参考环境垫片：`scatter_` 去掉 torch_scatter 2.x 已删除的 `fill_value` 参数（只用 'add'，旧默认值 0 与新版相同）；
`collections.Iterable` 等 Python 3.10 删除的别名）。
新实现 = 移植后代码 + PyG 2.6.1。

| 脚本 | 测什么 | 判定 |
|---|---|---|
| check_data.py | NCI1、COLLAB 用 `deg+odeg100` 处理后的 x / edge_index / y / slices、len、num_features、num_classes，以及**每个图**的 get()；pre-training 和 finetuning 各测一次 | 全部 `torch.equal` |
| check_model.py | GCNConv（edge_norm True/False，含自环、重边、孤立尾节点的非对称随机图）前向和梯度；GCNConv.norm；FeatureExpander（AK=0/1/3，有无 x）；完整 ResGCN（真实 NCI1/COLLAB batch）forward / forward_cl / loss_cl / 全部参数梯度，train 和 eval 两种模式；参考模型 state_dict strict load；flow 方向灵敏度对照 | CPU：max\|diff\| = 0；GPU：相对误差 ≤ 1e-5（梯度 ≤ 1e-4），并打印参考版自身重复运行的差作为非确定性基准 |
| check_kfold.py | 语义陷阱1：finetuning `k_fold` 的 train/test/val 下标（10 折 × semi_split 10/100 × NCI1/COLLAB）以及每个子集按顺序的内容摘要；并演示原写法在 2.x 下报错 | 全部相同 |
| check_pretrain_views.py + compare_views.py | 语义陷阱2：直接调用原 `train_eval.train()`，用只记录输入的假模型，记录每个 epoch、每个 batch 两个视图的 x/edge_index/batch 摘要，以及每个 epoch 后原数据集 x 的摘要；ref / 移植后 / 移植后去掉 clone 三个版本用相同种子比较 | 移植后与 ref 逐 batch 完全相同、原数据集不被改动 |
| check_aug_dataset.py | 新增代码（表B Aug.）：`finetuning/aug_dataset.py` 的分发代码与 pre-training `get()` 逐行一致；NCI1/COLLAB × 1%/10% 训练子集 × 9 种增强设置，同种子连取 2 遍，与 pre-training `get()` 逐图相同；finetuning 数据集存储和缓存不被改动；DataLoader 能 collate | 全部相同 |

## 运行
```
bash tests/semisupervised_TU/setup_ref.sh     # 建参考环境到 tests/semisupervised_TU/_ref/（不进 git）
bash tests/semisupervised_TU/run_all.sh       # 测试1–5，日志写到 runs/semiTU_tests/，最后打印各 RESULT 行
```
`time_probe.sh`：预训练计时探针（不是测试）。

# 实验计划
 
统一约定：增强比例默认 0.2；每个结果报告"均值 ± 标准差"；最终表格加一列"复现 − 论文"。
顺序：阶段0 → 表A → 表B(TU) → 图1 → 表C → 图2 → 表B(MNIST/CIFAR10)。
ZINC 预训练耗时最长，表C 的微调流程一跑通就立刻挂上。
 
## 阶段0 只读调研（不改代码）
- 读四个子目录，列出每个目录依赖的旧版 API（PyG、torch_scatter、DataLoader、Data/Batch、rdkit、DGL 等）和预计的移植难点
- 读 `semisupervised_TU/*/aug.py`、`unsupervised_TU/aug.py`、`transferLearning_MoleculeNet_PPI/chem/loader.py` 里的增强实现，回答：
  - 两个视图是不是都做了增强，还是一个是原图？
  - 增强是按图抽取还是按 batch 抽取（看 `__getitem__`）？
  - random2/3/4 和 `random` 分别是怎么抽样的？
- 确认 `--semi_split` 的含义（10 和 100 分别对应 10% 和 1% 标签吗？）
- 全部写进 `PORTING_NOTES.md`
## 表A 无监督（论文表 4）——`unsupervised_TU/`
- 入口：`./go.sh $GPU $DATASET $AUG`（内部循环 5 个种子，调用 `gsimclr.py`）；需先 `mkdir logs`
- 数据集：NCI1、PROTEINS、DD、MUTAG、COLLAB、RDT-B（REDDIT-BINARY）、RDT-M5K（REDDIT-MULTI-5K）、IMDB-B（IMDB-BINARY）
- 增强：分子/生物图 random2；稀疏社交图 random3；稠密社交图 random4（具体每个数据集用哪个，以阶段0查到的 README/论文附录为准）
- 冒烟测试：MUTAG，1 个种子
- 这一步也是验证 `graphcl` 环境是否正确
## 表B 半监督（论文表 3）——`semisupervised_TU/`
- 流程：`pre-training/main.py` 预训练 → `finetuning/main_cl.py` 微调
- 1% 标签：NCI1、COLLAB、GITHUB
- 10% 标签：NCI1、PROTEINS、DD、COLLAB、RDT-B、RDT-M5K、GITHUB
- 方法：baseline（从零训练）、Aug.（只增强不对比）、GraphCL；各 5 个种子（suffix 0–4）
- 阶段0 时确认 baseline 和 Aug. 分别对应哪个入口和参数
### 半监督范围（2026-11-30 用户决定）
- **必做**：下面的最小实验范围（NCI1、COLLAB；表B + 图1 + 图2）
- **有空再补**：表B 的 PROTEINS、DD、RDT-B，都是 10% 标签（baseline、Aug.、GraphCL 各 5 个 suffix）
- **不做**：GITHUB（1% 和 10%）、RDT-M5K、MNIST/CIFAR10（`semisupervised_MNIST_CIFAR10/`，因此也不搭 `graphcl-dgl` 环境），以及图1 热力图的 PROTEINS、RDT-B
- 图2 的 maskN × {RDT-B, COLLAB} 这次没有说到，仍按下文"可选"处理，等用户决定
### 最小实验范围（2026-11-30 用户决定，先做这一版，其余数据集等最小版完成后再补）
三项都用 `semisupervised_TU/`，lr=0.001、model_epoch=100（§4 第3条）。标签率：`--semi_split 100`=1%，`--semi_split 10`=10%。

| 实验 | 范围 | 预训练次数 | 10 折微调次数 |
|---|---|---|---|
| 表B | NCI1（random2）、COLLAB（random4）× {1%, 10%} × {baseline, Aug., GraphCL}，suffix 0–4 | GraphCL 2 数据集 × 5 suffix = 10（两个标签率共用） | GraphCL 20、baseline 20、Aug. 20 |
| 图1 | NCI1 + COLLAB，1% 标签，25 种组合（run.sh 参数 0–24），每格 1 次（suffix 0） | 50 | 50 |
| 图2 | permE × {NCI1, COLLAB}，视图A = none，视图B = permE，比例 0/0.05/0.10/0.15/0.20，每点 1 次（suffix 0），**1% 标签**（见 PORTING_NOTES §5） | 10 | 10 |
| 合计 | | 70 | 120 |

- 图1/图2 的"从零训练"参考线 = 表B 的 1% baseline（5 个 suffix 的均值），不单独再跑。
- 图2 比例 0.20 那一点与图1 的 (none, permE) 格子是同一配置；比例 0 应与 none×none 格子接近（自查用）。仍按每点 1 次单独跑，不复用。
- 最小版完成后，有空再补表B 的 PROTEINS、DD、RDT-B（10%）；GITHUB、RDT-M5K、图1 的 PROTEINS/RDT-B 不做（见上面"半监督范围"）。
- **以后加做时的标签率**（PORTING_NOTES §5）：图2 的 maskN × RDT-B 参考线对应 **10%** 标签（论文 86.63）；maskN × COLLAB 为 1%。（图1 的 PROTEINS、RDT-B 原为 10%，现已不做。）

## 图1 增强配对热力图（论文图 2）——`semisupervised_TU/`
- 官方 `finetuning/run.sh` 已实现：参数 2 取 0–24，对应 {none, dropN, permE, maskN, subgraph} 两两组合
- 1% 标签
- 范围：NCI1 + COLLAB（50 组）；PROTEINS、RDT-B 不做（2026-11-30 用户决定）
- 格子数值 = GraphCL 准确率 − 从零训练准确率
- 顺手保存预训练 loss 曲线（对应论文图 3）
## 表C 迁移学习（论文表 5）——`transferLearning_MoleculeNet_PPI/chem/`
- 数据：按 snap-stanford/pretrain-gnns 的说明下载（ZINC 约 200 万分子 + 8 个 MoleculeNet 数据集）
- 步骤：
  1. 先跑 No Pre-Train 微调（不加载模型），检查微调流程
  2. 用仓库自带的 `models_graphcl/graphcl_80.pth` 跑一次微调，看能否接近论文数字（验证移植正确性）
  3. 自己预训练：`python pretrain_graphcl.py --aug1 random --aug2 random`，挂后台，保存第 80 个 epoch 的模型
  4. 用自己的模型微调：`finetune.sh <dataset>`，scaffold 划分，10 个 runseed，100 epoch
- 数据集：BBBP、Tox21、ToxCast、SIDER、ClinTox、BACE（6 个）；指标 ROC-AUC
- ~~MUV、HIV~~：2026-11-28 因算力有限去掉（PORTING_NOTES §4 第11条），No Pre-Train / 官方 checkpoint / 自训模型的微调都不再跑这两个
- 生物（PPI）放最后，时间不够就不做
## 图2 增强强度曲线（论文图 4）——`semisupervised_TU/`
- 视图A 为原图（none），视图B 用一种增强，比例 0 / 0.05 / 0.10 / 0.15 / 0.20；同时画从零训练的参考线
- 最低：permE × {NCI1, COLLAB}（10 组）
- 可选：maskN × {RDT-B（10% 标签）, COLLAB（1% 标签）}
- 自查：比例 0 处应和热力图 none × none 那一格一致
## ~~表B 补充：MNIST / CIFAR10~~——`semisupervised_MNIST_CIFAR10/`（2026-11-30 用户决定不做，以下保留原计划备查）
- 环境 `graphcl-dgl`，按 benchmarking-gnns 搭环境、下载数据
- 预训练：`python main_superpixels_contrastive.py --config 1 --aug nn --head --gpu_id 0`
- 微调：`python main_superpixels_graph_classification.py --config 1 --aug 0 --load_model --head --gpu_id 0`
- 最耗时，放最后；时间不够就只做 1% 或只做 MNIST
## 不做
`unsupervised_Cora_Citeseer/`、`adversarialRobustness_Component/`、期中实验扩展
- 半监督（2026-11-30 用户决定）：GITHUB、RDT-M5K、MNIST/CIFAR10（含 `graphcl-dgl` 环境）、图1 热力图的 PROTEINS 和 RDT-B
- 半监督表B 的 GAE、Infomax（及论文表3 其他预训练对比方法）：不跑（用户确认，2026-12-03 补记）。官方仓库 `pre-training/` 只有 GraphCL 对比预训练，GAE/Infomax 的预训练模型不在仓库里（PORTING_NOTES §1.5）；表B 这几行如需展示，直接引用论文数字
 
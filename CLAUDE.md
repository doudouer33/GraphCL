# GraphCL 复现项目
 
数据挖掘课程作业：复现 GraphCL（NeurIPS 2020，https://arxiv.org/abs/2010.13902）。
本仓库 fork 自官方代码 https://github.com/Shen-Lab/GraphCL，目标是移植到新版本环境，并尽量复现论文报告的数字。
截止日期 12/10。任务清单见 `PLAN.md`，当前进度见 `PROGRESS.md`。
 
## 目录（四套独立代码，互不共享）
- `unsupervised_TU/`：表A 无监督，GIN + SVM，原环境 PyG 1.6.0
- `semisupervised_TU/`：表B、图1、图2 半监督，GCN，原环境 torch 1.4 + PyG 1.1.0；分 `pre-training/` 和 `finetuning/`
- `transferLearning_MoleculeNet_PPI/`：表C 迁移学习，原环境 torch 1.0.1 + PyG 1.0.3 + rdkit 2019；基于 snap-stanford/pretrain-gnns
- `semisupervised_MNIST_CIFAR10/`：表B 的 MNIST/CIFAR10，**用 DGL**，基于 graphdeeplearning/benchmarking-gnns
- `unsupervised_Cora_Citeseer/`、`adversarialRobustness_Component/`：不做，不要动
 
## 环境（在 4090 服务器上）
- `graphcl`：新版 torch 2.x + PyG 2.x + rdkit，供前三个目录共用
- `graphcl-dgl`：只给 `semisupervised_MNIST_CIFAR10/` 用
- 实际安装的版本号记录在 `PORTING_NOTES.md` 开头
 
## 硬性规则
1. **只做让代码在新版本上跑通的最小改动，不改算法语义。** 增强种类、增强比例、增强抽样方式（按图还是按 batch）、哪个视图是原图、损失函数、超参数默认值、评估协议，全部保持原样。即使看起来像 bug 也不要修，记录到 `PORTING_NOTES.md` 的"疑似问题"一节，由我决定。
2. 每一处改动都在 `PORTING_NOTES.md` 记一条：文件、原写法、新写法、原因。
3. 遇到修不动的问题，**不许**通过删数据集、跳过增强、缩小评估范围、改 epoch 数等方式绕过。尝试三次还不行就停下来，把情况写进 `PROGRESS.md` 并告诉我。
4. 汇报结果时必须引用日志里的原始数字，不要只给总结。
5. 先冒烟测试（1 个种子、少量 epoch、小数据集），通过后再全量跑。
6. 长任务用 tmux 或 nohup 挂起，日志写到 `runs/<实验名>/` 下，不要在会话里等待它结束。
7. 每完成一个节点：更新 `PROGRESS.md`，然后 git commit（提交信息写清楚做了什么）。
 
## 结果格式
所有结果追加写入 `results/<表名>.csv`，列为：
`dataset, method, aug1, aug2, aug_ratio, label_rate, seed, metric, value, log_path`
notebook（`analysis.ipynb`）只负责读 CSV、出表、画图，不放训练代码。
 
## 不要做
- 不要 `rm -rf` 数据目录或 `runs/`、`results/`
- 不要改系统级环境或 CUDA 驱动
- 不要重构、重命名或"整理"原代码
 
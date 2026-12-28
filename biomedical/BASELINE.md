# Hetionet 上的 MetaPath2Vec 基准

[原论文](https://academic.oup.com/nargab/article/6/2/lqae049/7671327) 使用 DisGeNET curated v7.0 的 84,037 条正例，研究了 HPO、GO 等信息源及不同关联比例，并通过交叉验证选择模型。本实验沿用其 MetaPath2Vec、向量拼接和 RBF SVM（C=10）组合。数据规模、负例来源、游走和评价协议均按课程任务调整，分数只与本项目 GraphCL 比较。

- Hetionet v1.0 仅保留 DaG、GiG、GpBP 及反向边。训练图中的 DaG 恰好等于训练正例。沿用固定 70/10/20 划分和 1:1 负例，种子 42。仅用训练集拟合标准化器和分类器，验证集用于冒烟检查，无网格搜索。
- 主路径 Disease → Gene → Gene → Biological Process → Gene → Disease 循环 20 步。另从有相应出边的节点出发，分别按 GiG、GpBP、反向 GpBP、反向 DaG 往返 4 步，覆盖仅有单类关系的节点。各路径每个起点每轮游走 5 次，窗口 5，每个正窗口对应 5 个负窗口。过滤含 PyG 占位节点的窗口，所有有效窗口等权，共享 128 维向量。PyG 2.6.1 的采样接口 _sample 依赖当前版本。Adam 学习率 0.005，批量 4096 个正窗口，30 轮。
- 主路径有效窗口 85,088 / 341,700（24.90%），其余窗口遇到缺少下一类出边的节点。短路径窗口占多数。24 个训练图孤立基因使用其余基因平均向量，无法区分这些孤立基因。分组按训练关联数，低组至多 16，中组 17–59，高组至少 60。
- 使用疾病在前、基因在后的 256 维特征，StandardScaler 后输入 SVC（gamma=scale）。ROC-AUC 和平均精度使用 decision_function，分类指标使用 predict。GraphCL 使用既有预测概率和 0.5 阈值。两者逐行核对测试集。

在仓库根目录使用 graphcl 环境运行以下命令。汇总需要本地已有 GraphCL-Both 预测和指标。

```sh
python biomedical/baseline.py --smoke
python biomedical/baseline.py
python biomedical/compare_baseline.py
```

正式结果在 `biomedical/results/baseline/`。本地 `embeddings.pt` 以全局 entity_id 为行号。按上述顺序拼接后依次调用 `scaler.joblib` 的 transform 与 `classifier.joblib` 的 decision_function。分数越大代表模型越倾向正类，分数不表示概率。

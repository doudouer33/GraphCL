# 目标疾病基因排序

在仓库根目录使用 graphcl 环境执行 `python biomedical/ranking.py`。需要原训练图、实体映射、固定划分、两组本地模型及原测试预测。全程只推理。DOID:90 使用 Hetionet 原名 degenerative disc disease，与 IDD 的对应关系待核实。

- 每个疾病先对 17,576 个基因打分。baseline 为 MetaPath2Vec + SVM 的 decision_function，graphcl 为 GraphCL-Both 的 sigmoid 输出。各模型独立降序，完全同分时按全局整数基因 ID 升序，排名从 1 开始。
- 评价排除训练和验证正例。各病目录的 test_ranks 表保留全部测试正例。metrics.csv 中 hit@K 表示前 K 名至少命中一次，recall@K 为命中数除以该病测试正例数，rr 为首个命中名次的倒数。macro.csv 对疾病等权平均，rr 的平均值为 MRR。曲线横轴用对数刻度。
- 未知候选排除所有已知正例，重新从 1 排名。各病目录提供 top10 并排表、两份 top50 和 GraphCL 基因名称列表。overlap.csv 按原始基因 ID 统计交集。未知仅表示当前图谱没有记录，结果供课程分析。
- full/ 保留在本地，以疾病整数 ID 命名（11505 对应 DOID:90，11438 对应 DOID:1686，11434 对应 DOID:14330）。scores 为全部打分，evaluation 和 unknown 分别为两种完整排序。

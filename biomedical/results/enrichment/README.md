# Top50 功能富集统计口径

运行 `python biomedical/enrichment.py`。输入为 ranking 中六份未知关联 Top50，按原始 Gene ID 核对 Hetionet 名称，按基因符号精确匹配，不扩展别名。三种疾病保留原始名称，DOID:90 与 IDD 对应关系待核实。

- Enrichr 提供 GO_Biological_Process_2025 和 KEGG_2021_Human。sources.csv 记录下载地址、版本及 SHA-256。原始 GMT 缓存在 biomedical/data/annotations/，不上传。库更新时需核对校验值。
- 17,576 个参与预测的人类基因分别与注释库取交集。GO BP 背景 13,342 个，KEGG 背景 7,441 个。仅在该库背景中的候选计入查询集。summary.csv 列出未匹配符号，缺失可能源于注释覆盖或命名差异。
- SciPy 单侧超几何检验计算至少命中观察数量的概率。每个疾病、模型、库组合独立对全部背景非空条目做 Benjamini–Hochberg 校正，计入零命中条目。Adjusted P-value < 0.05 判为显著。Overlap 为命中数除以该条目在背景中的基因数。图按校正值、原始值、名称依次升序取前十个显著条目。
- similarity.csv 按完整 Top50 原始基因 ID 比较，Jaccard 为所列疾病交集大小除以并集大小，含三集合比较。
- 训练图含 GpBP，GO BP 结果不能作为完全独立的外部验证。条目可能共享大量基因。显著条目数不能衡量模型优劣，富集结果也不能证明疾病因果关系。

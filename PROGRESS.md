# 进度
 
每完成一个节点更新一次。新会话开始时先读这里。
 
## 当前状态
- 阶段：阶段0 完成；下一步搭 graphcl 环境（开始前需先看 PORTING_NOTES.md §4 待决定事项）
- 正在后台跑的任务：无
- 卡住的问题：无
## 节点清单
- [x] 阶段0 只读调研，写好 PORTING_NOTES.md
- [ ] 环境 graphcl 搭好
- [ ] 表A：MUTAG 冒烟测试通过
- [ ] 表A：8 个数据集全量
- [ ] 表B(TU)：冒烟测试通过
- [ ] 表B(TU)：全量
- [ ] 图1：NCI1 + COLLAB
- [ ] 表C：No Pre-Train 微调跑通
- [ ] 表C：官方 checkpoint 微调验证
- [ ] 表C：ZINC 预训练已挂上
- [ ] 表C：自训模型微调 8 个数据集
- [ ] 图2：permE × {NCI1, COLLAB}
- [ ] 环境 graphcl-dgl 搭好
- [ ] 表B：MNIST / CIFAR10
- [ ] analysis.ipynb 出全部表和图
## 日志
（格式：日期 — 做了什么 — 结果/数字 — 下一步）
 
- 2026-11-28 — 阶段0 只读调研：读完 unsupervised_TU / semisupervised_TU / chem / MNIST_CIFAR10 的增强与训练代码及论文正文+附录 — 无训练数字；确认 semi_split 10→10%、100→1%（训练折的比例）；发现 baseline/Aug. 无入口、subgraph 邻居不扩张等，见 PORTING_NOTES.md §3/§4 — 下一步：等待 §4 决定，搭 graphcl 环境

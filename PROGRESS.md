# 进度
 
每完成一个节点更新一次。新会话开始时先读这里。
 
## 当前状态
- 阶段：表A 全量运行中（6/8 完成）；chem 移植已改入仓库，数据已转换（PORTING_NOTES §4 第9、10条）
- 正在后台跑的任务：
  - tmux `tableA`（8 个窗口）：表A 全量，每个数据集 `./go.sh 0 <DS> <AUG>`，日志 `runs/tableA/<DS>_<AUG>.log`，跑完生成 `<DS>_<AUG>.done`（EXIT=0 为正常）。启动脚本 `runs/tableA/launch.sh`。全部跑完后执行 `python tools/collect_tableA.py` 生成 results/tableA.csv
  - tmux `tableC_pretrain`：ZINC 预训练（README 命令原样），日志 `runs/tableC_pretrain/pretrain.log`，跑完生成 `pretrain.done`。会覆盖 chem/models_graphcl/graphcl_{20,40,60,80}.pth（**不要 git add**），官方备份在 models_graphcl_official/。启动脚本 `runs/tableC_pretrain/launch.sh`
  - tmux `tableC_ft`（12 个窗口；hiv/muv 的 4 个已按 §4 第11条停止）：No Pre-Train 和官方 graphcl_80（用备份路径）× 6 个数据集（bace、bbbp、clintox、sider、tox21、toxcast），每个 10 个 runseed × 100 epoch；目录 `runs/tableC_ft/<method>/<DS>/`（run.log、result.log、run.done）。启动脚本 `runs/tableC_ft/launch.sh`
- 卡住的问题：无
## 节点清单
- [x] 阶段0 只读调研，写好 PORTING_NOTES.md
- [x] 环境 graphcl 搭好
- [x] 表A：MUTAG 冒烟测试通过（另加 IMDB-BINARY/random4）
- [ ] 表A：8 个数据集全量
- [ ] 表B(TU)：冒烟测试通过
- [ ] 表B(TU)：全量
- [ ] 图1：NCI1 + COLLAB
- [x] 表C：No Pre-Train 微调跑通（冒烟测试；全量在跑）
- [ ] 表C：官方 checkpoint 微调验证
- [x] 表C：ZINC 预训练已挂上
- [ ] 表C：自训模型微调 6 个数据集（去掉 hiv/muv，§4 第11条）
- [ ] 图2：permE × {NCI1, COLLAB}
- [ ] 环境 graphcl-dgl 搭好
- [ ] 表B：MNIST / CIFAR10
- [ ] analysis.ipynb 出全部表和图
## 日志
（格式：日期 — 做了什么 — 结果/数字 — 下一步）
 
- 2026-11-28 — 阶段0 只读调研：读完 unsupervised_TU / semisupervised_TU / chem / MNIST_CIFAR10 的增强与训练代码及论文正文+附录 — 无训练数字；确认 semi_split 10→10%、100→1%（训练折的比例）；发现 baseline/Aug. 无入口、subgraph 邻居不扩张等，见 PORTING_NOTES.md §3/§4 — 下一步：等待 §4 决定，搭 graphcl 环境
- 2026-11-28 — 搭 graphcl 环境：torch 2.5.1+cu124、PyG 2.6.1、torch_scatter 2.1.2、rdkit 2026.09.2，版本见 PORTING_NOTES §0 — 导入与 GPU 自检通过（scatter_add、GINConv 在 cuda 上可跑）— 下一步：后台下载 chem 数据、备份官方 checkpoint、移植 unsupervised_TU
- 2026-11-28 — 后台下载 chem_dataset.zip（tmux dl_chem）；备份官方 checkpoint graphcl_{20,40,60,80}.pth → chem/models_graphcl_official/，sha256 与原文件一致（graphcl_80: cc8f685a…）— 下一步：列 unsupervised_TU 改动清单，等确认
- 2026-11-28 — 移植 unsupervised_TU（aug.py 4 类改动，见 PORTING_NOTES §2）；冒烟测试（go.sh 同款命令，种子 0，日志 runs/tableA_smoke/）— MUTAG/random2: ep10 `0.8780701754385966 0.856140350877193`，ep20 `0.861111111111111 0.8994152046783626`；IMDB-BINARY/random4: ep10 `0.701 0.7070000000000001`，ep20 `0.713 0.714`（每行为 SVC val、test 准确率）— 下一步：表A 8 个数据集 × 5 种子全量
- 2026-11-28 — chem 下载：wget 单连接约 25KB/s；试过 curl 续传、分段、4 路并行均被限速；中途发现旧 wget 进程未随 tmux 退出、与 curl 同写一个文件，已结束进程、删除不完整 zip，改用 download.sh 从 0 重新下载 — 下一步：下完后 unzip -t 校验
- 2026-11-28 17:03 — 按用户要求停止 dl_chem 下载并删除不完整 zip，改由用户自行下载 chem_dataset.zip（2513247210 字节）放到 transferLearning_MoleculeNet_PPI/chem/ — 下一步：收到后 unzip -t 校验、解压、processed/ → processed_old/
- 2026-11-28 17:50 — chem 数据：用户上传 chem_dataset.zip（2513247210 字节，`unzip -t` 无错误）→ 解压到 transferLearning_MoleculeNet_PPI/chem/dataset/（19G）；16 个数据集的 processed/ 全部改名为 processed_old/（未删）；表C 用到的 zinc_standard_agent + 8 个 MoleculeNet 的 raw 均在。注意 bbp/ 只有 processed_old、没有 raw（代码不使用，bbbp 才是 BBBP）— 下一步：移植 chem 代码（先列改动清单待确认），重新 process ZINC
- 2026-11-28 21:25 — 表A 进度检查：6/8 完成且 EXIT=0（MUTAG、NCI1、PROTEINS、DD、IMDB-BINARY、REDDIT-BINARY）；COLLAB 完成种子 0–2、在跑种子 3；REDDIT-MULTI-5K 完成种子 0、种子 1 已过 ep10。按日志修改时间粗估：COLLAB 约 1.5h/种子（约 11-29 00:30 完成），RDT-M5K 约 3h/种子（约 11-29 上午完成）。collect_tableA.py 尚未运行 — 下一步：两者 .done 出现后运行 collect
- 2026-11-28 21:25 — PORTING_NOTES §4 第8条：表A 报告口径（主结果 = ep20 svc_test_acc；附列 = 按 svc_val_acc 在 ep10/ep20 中选 epoch 的 test acc）— 下一步：chem 移植试跑（scratchpad 副本）
- 2026-11-28 21:50 — chem 移植试跑（scratchpad 副本，仓库未改）：model.py 4 个 Conv 改为 `super().__init__(aggr=aggr, flow='target_to_source', node_dim=0)` + `add_self_loops(...)[0]` + `propagate(edge_index, ...)`；与按 PyG 1.0.3 源码手写的参考实现在非对称图上逐元素比较，GIN/GCN/SAGE/GAT 的 max|diff| 都是 0；官方 graphcl_80.pth strict load `<All keys matched successfully>`（57/57 个键）。loader.py `keys()`、`__cat_dim__`。数据：用新 rdkit 重新 process 时，tox21/hiv/clintox/sider 报错，toxcast 分子数 8579≠8576，bbbp/bace/muv 有少量分子边属性不同（ZINC 前 10 万中有 11 个）；改为把 processed_old 转换成新格式（ZINC 37 s，8 个下游数据集 7 s，图数与原文件一致）。scaffold 划分在 tox21/hiv 上有 15 个 SMILES 无法被新 rdkit 解析，splitters.py 加兜底后 8 个数据集微调各 1 epoch 都能跑通。ZINC 重新 process 实测 2 万分子 16.3 s、10 万分子 87.1 s，估算全量约 30 min。预训练 1 epoch 用时 437 s（loss 4.669170880216987，峰值内存 10.5 GB），估算 99 epoch 约 12 h。两视图实测不相同 — 下一步：等用户确认改动清单和数据处理方式
- 2026-11-28 22:01 — 用户确认 chem 改动 1–6 和方案 A（§4 第9、10条，第5条作废）。model.py/loader.py/splitters.py 改入仓库（与 scratchpad 中测试过的文件逐字节相同），新增 tools/convert_chem_processed.py；转换 zinc_standard_agent + 8 个下游数据集的 processed_old → processed/，用时 25.5 s，新增 4.8G（磁盘剩 133G），图数：ZINC 2000000、bbbp 2039、tox21 7831、toxcast 8576、sider 1427、clintox 1477、muv 93087、hiv 41127、bace 1513（runs/chem_convert/convert.log）— 下一步：把等价性测试搬到 tests/chem/ 并在仓库代码上重跑
- 2026-11-28 22:04 — 等价性测试搬进 tests/chem/（check_model、check_flow_control、two_view_probe、check_scaffold_fallback，说明见 tests/chem/README.md），在仓库代码上重跑，日志 runs/chem_tests/：4 个 Conv 的 max|new-ref| 都是 `0.000e+00`；官方 graphcl_80 strict load `<All keys matched successfully>`（57/57）；flow 对照：对称图 `0.0`、非对称图 `1.876882553100586`；两视图在 nw=8/0 下前 16 个 batch 中相同的个数都是 0；走 scaffold 兜底的分子总数 15（tox21 8、hiv 7），其余分子与原路径结果不同的个数为 0 — 下一步：tmux 挂 ZINC 预训练
- 2026-11-28 22:28 — 表C 后台任务：ZINC 预训练 22:04:37 启动；epoch 1（无微调并行）`7813it [07:01]`，loss `4.673534254586515`；22:12:09 启动 16 个微调后，epoch 2 为 `7813it [11:54]`。微调前 729 s 的速度（s/epoch）：bace 3.9、bbbp 4.2、clintox 3.5、sider 3.7、tox21 11.6/13.3、toxcast 15.8/17.8、hiv 66.3/72.9、muv 182.2（官方/No Pre-Train），无报错。按当前速度：小数据集 1–5 h，hiv 约 18–20 h，muv 约 50 h（小数据集跑完后会变快）；预训练前期约 12 min/epoch，预计 11-29 下午到傍晚跑完，epoch 80 的 checkpoint 会更早出来 — 下一步：微调全部完成后写 collect 脚本汇总到 results/tableC.csv；预训练出 graphcl_80 后跑自训模型微调
- 2026-11-28 22:58 — 用户决定表C 去掉 hiv、muv（§4 第11条；PLAN 表C 已同步）。停掉 tableC_ft 的 nopr_hiv、nopr_muv、grap_hiv、grap_muv 4 个窗口，确认没有残留进程；停止时都在 runseed 0：官方 hiv 44 epoch（最后一行 `val: 0.788044 test: 0.760582`）、No Pre-Train hiv 43 epoch（`val: 0.728478 test: 0.662485`）、官方 muv 19 epoch（`val: 0.737885 test: 0.731144`）、No Pre-Train muv 19 epoch（`val: 0.684710 test: 0.679886`），这些都不是结果。日志保留，各目录有 run.stopped 标记。剩 12 个微调任务 + 预训练在跑 — 下一步：微调完成后汇总；自训模型微调只跑 6 个数据集

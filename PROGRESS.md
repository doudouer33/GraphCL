# 进度
 
每完成一个节点更新一次。新会话开始时先读这里。
 
## 当前状态
- 阶段：表A 全量完成（results/tableA.csv）；表C 的 ZINC 预训练、No Pre-Train 和官方 graphcl_80 微调完成（results/tableC.csv）。当前：semisupervised_TU 移植（只写代码、冒烟，不启动正式训练）。待办：表C 自训 graphcl_80 微调 6 个数据集（还没跑）
- 正在后台跑的任务：无（tableA、tableC_pretrain、tableC_ft 三个 tmux 会话在 11-30 检查时都已自行退出，所有 .done 都是 EXIT=0）
  - 注意：chem/models_graphcl/graphcl_{20,40,60,80}.pth 现在是**自训模型**（11-29 01:00–07:57 写入），**不要 git add**；官方模型在 models_graphcl_official/
  - 日志位置：表A `runs/tableA/<DS>_<AUG>.log`；预训练 `runs/tableC_pretrain/pretrain.log`；微调 `runs/tableC_ft/<method>/<DS>/{run.log,result.log}`
  - 汇总脚本：`python tools/collect_tableA.py`、`python tools/collect_tableC.py`（都是追加写入、去重）
- 卡住的问题：无。待用户决定的异常见 11-30 日志条目
## 节点清单
- [x] 阶段0 只读调研，写好 PORTING_NOTES.md
- [x] 环境 graphcl 搭好
- [x] 表A：MUTAG 冒烟测试通过（另加 IMDB-BINARY/random4）
- [x] 表A：8 个数据集全量（5 种子，results/tableA.csv）
- [x] 表B/图1/图2 最小实验范围写进 PLAN.md（2026-11-30）
- [ ] semisupervised_TU 移植：scratchpad 试跑 + 改动清单（待用户确认后改仓库）
- [ ] 表B 新增代码：baseline（--from_scratch）、Aug.（待用户确认实现方式）
- [ ] 表B(TU)：冒烟测试通过
- [ ] 表B(TU) 最小版：NCI1、COLLAB × {1%, 10%} × {baseline, Aug., GraphCL} × 5 suffix
- [ ] 图1 最小版：NCI1 + COLLAB，1%，25 组合 × 1 次
- [x] 表C：No Pre-Train 微调 6 个数据集全量（10 runseed，results/tableC.csv）
- [x] 表C：官方 checkpoint 微调验证（6 个数据集都在论文值 ±1 以内）
- [x] 表C：ZINC 预训练完成（99 epoch，graphcl_20/40/60/80.pth 已保存）
- [ ] 表C：自训模型微调 6 个数据集（去掉 hiv/muv，§4 第11条）——**待办，还没跑**（2026-11-30 确认）
- [ ] 图2 最小版：permE × {NCI1, COLLAB}，1% 标签，比例 0/0.05/0.10/0.15/0.20 × 1 次
- [ ] 表B/图1/图2 其余数据集（最小版完成后再补）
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
- 2026-11-30 — 结果检查（未启动任何训练）：tableA 8 个、tableC_pretrain、tableC_ft 12 个的 .done 都是 EXIT=0，三个 tmux 会话已自行退出，没有残留进程；所有日志中 NaN 0 处、Traceback/Error 0 处。只有弃用类警告（InMemoryDataset `data` 访问、torch.load weights_only、data.DataLoader），外加两类原代码行为：rdkit `not removing hydrogen atom without neighbors`（bbbp 每个 run.log 400 次、sider 130 次、tox21/toxcast 10 次，scaffold 划分解析 SMILES 时打印），toxcast `Some target is missing!` / `Missing ratio: 0.011345`（每个 run.log 2000 次，固定 7/617 个任务在 val/test 中只有单一类别被跳过，finetune.py:68-75）— 下一步：汇总
- 2026-11-30 — 表A 汇总：运行 collect_tableA.py → results/tableA.csv 160 行（8 数据集 × 5 种子 × 4 指标）。主结果 ep20 test acc（均值 ± 样本标准差，%）/ 论文表4 / 差：NCI1 78.44±0.23 / 77.87±0.41 / +0.57；PROTEINS 74.19±0.23 / 74.39±0.45 / −0.20；DD 78.29±0.53 / 78.62±0.40 / −0.33；MUTAG 87.15±2.29 / 86.80±1.34 / +0.35；COLLAB 70.67±0.68 / 71.36±1.15 / −0.69；RDT-B 90.28±0.49 / 89.53±0.84 / +0.75；RDT-M5K 55.61±0.36 / 55.99±0.28 / −0.38；IMDB-B 70.84±0.75 / 71.14±0.44 / −0.30。按 val 选 epoch 的附列：78.67±0.37、74.46±0.46、78.27±0.81、88.09±1.58、70.58±0.48、90.43±0.24、55.59±0.39、71.54±0.96。论文值取自 arXiv:2010.13902v3 表4 — 下一步：无
- 2026-11-30 — 表C 预训练检查：pretrain.log 中 epoch 1–99 全部有记录；loss ep1 `4.673534254586515`、ep20 `3.9670129061874317`、ep40 `3.768025922695928`、ep60 `3.6865477549744434`、ep80 `3.6604375931390587`、ep99 `3.66760373649563`（最低 ep83 `3.6449637256174587`）；ep15（+0.134）、ep71（+0.083）、ep84（+0.096）有明显回升。graphcl_{20,40,60,80}.pth 写入时间 11-29 01:00/03:19/05:38/07:57，sha256 与官方不同，57 个键和形状与官方一致，权重全部有限 — 下一步：自训模型微调
- 2026-11-30 — 表C 微调汇总：新增 tools/collect_tableC.py → results/tableC.csv 120 行（6 数据集 × 2 方法 × 10 runseed；hiv/muv 无 result.log 被跳过）；每个 run.log 都有 1000 行 epoch 输出，result.log 的值与 run.log 每个 runseed 最后一个 epoch 的 test 值逐一核对一致。ROC-AUC（均值 ± 样本标准差，%）/ 论文表5 / 差 —— No Pre-Train：BBBP 68.70±1.51 / 65.8±4.5 / +2.90；Tox21 73.83±0.61 / 74.0±0.8 / −0.17；ToxCast 62.54±0.72 / 63.4±0.6 / −0.86；SIDER 57.52±1.61 / 57.3±1.6 / +0.22；ClinTox 62.63±2.84 / 58.0±4.4 / +4.63；BACE 77.83±2.36 / 70.1±5.4 / +7.73。官方 graphcl_80：BBBP 69.61±0.99 / 69.68±0.67 / −0.07；Tox21 74.10±0.62 / 73.87±0.66 / +0.23；ToxCast 62.91±0.44 / 62.40±0.57 / +0.51；SIDER 59.63±0.86 / 60.53±0.88 / −0.90；ClinTox 75.09±3.45 / 75.99±2.65 / −0.90；BACE 75.17±1.53 / 75.38±1.44 / −0.21。**待用户决定的异常（未处理）**：No Pre-Train 的 BBBP/ClinTox/BACE 比论文高 2.90/4.63/7.73；官方 ClinTox 标准差 3.45（runseed 7 为 67.22）；表A MUTAG 标准差 2.29（论文 1.34）；预训练 loss 在 ep15/71/84 回升 — 下一步：等用户决定；自训 graphcl_80 微调
- 2026-11-30 — 表B/图1/图2 最小实验范围写进 PLAN.md（用户决定）：表B NCI1、COLLAB × {1%,10%} × {baseline, Aug., GraphCL} × 5 suffix；图1 NCI1+COLLAB 1% 25 组合各 1 次；图2 permE × {NCI1, COLLAB} 比例 0–0.20 各 1 次。合计预训练 70 次、10 折微调 120 次。表C 自训模型微调记为待办 — 下一步：核对论文图2 图注基线
- 2026-11-30 — 核对论文基线（PORTING_NOTES §5）：60.72/70.40/57.46/86.63 在**论文 Figure 2（本项目图1）**的图注里，分别对应 NCI1 1%、PROTEINS 10%、COLLAB 1%、RDT-B 10%（表3 baseline 行唯一匹配）。论文 Figure 4（本项目图2）图注没有数字，渲染图片读出参考线 NCI1≈60.7、COLLAB≈57.5、RDT-B≈86.6，与上面一致 → 图1、图2 的 NCI1/COLLAB 都用 1% 标签 — 下一步：在 scratchpad 移植 semisupervised_TU
- 2026-11-30 — semisupervised_TU 移植试跑（scratchpad 副本，**仓库代码未改**）：8 处改动（清单见 PORTING_NOTES §6，待确认）；graphcl 环境追加 torchvision 0.20.1+cu124（--no-deps，原代码 import 需要）。与 原代码+PyG 1.1.0 源码 的等价性测试：数据处理 NCI1/COLLAB × pre-training/finetuning 全部 `equal=True`、逐图 get() `0/4110`、`0/5000` 不同；GCNConv/FeatureExpander/ResGCN 在 CPU 上 max|new-ref| 全部 `0.000e+00`，GPU 相对误差 ≤ `2.3e-06`；陷阱1 k_fold 下标与子集内容 10 折全部相同，原写法在 2.x 报 `ValueError: Found input variables with inconsistent numbers of samples: [100, 4110]`；陷阱2 移植后 6 个增强组合逐 batch 与 1.1.0 完全相同，去掉 clone 时 maskN/random4 从 epoch 2 起每个 batch 都不同、原数据集 x 被改写 — 下一步：冒烟测试、估算耗时
- 2026-11-30 — 冒烟测试（scratchpad 移植副本，前台运行，日志复制到 runs/semiTU_port_scratch/）：预训练 NCI1/random2 `--epochs 20` loss `4.379631689575176`→`4.226746249837017`，用时 `real 1m58.863s`；COLLAB/random4 `--epochs 20` loss `3.504916907119751`→`3.2318211650848387`，约 10 s/epoch，GPU 显存 8514 MiB；两者都写出 `_20_0.001_0.pt`。微调（`--model_epoch 20 --epochs 5`）四个组合都跑通：NCI1 1% `random2 random2: 0.6335766315460205 0.021371839568018913`、10% `0.7192214131355286 0.02262759394943714`；COLLAB 1% `random4 random4: 0.6155999898910522 0.03337064012885094`、10% `0.7314000129699707 0.023908158764243126`（只训 5 epoch，不是结果）。计时探针（s/epoch）NCI1：none 2.7、dropN 4.9、permE 3.8、maskN 4.2、subgraph 8.8、random2 6.6、none+permE0.05 3.4；COLLAB：none 4.9、dropN 8.8、permE 9.0、maskN 6.8、subgraph 17.0、random4 10.4。并行：NCI1 3 个同时跑每个 17.5 s/epoch（吞吐只提高 1.1 倍，CPU 瓶颈），COLLAB 2 个同时跑每个约 13 s/epoch（1.6 倍）。估算见回复/下一条 — 下一步：等用户确认 §6 改动清单和 baseline/Aug. 实现方式；不启动全量
- 2026-11-30 — 最小实验耗时估算（单任务顺序运行，按上一条实测速度 × 100 epoch）：每次预训练 NCI1/random2 约 11 min、COLLAB/random4 约 17 min，图1 每格 NCI1 4.5–14.7 min、COLLAB 8.2–28.3 min（subgraph 最慢）；每次 10 折微调 NCI1 1%/10% 约 105/144 s，COLLAB 1%/10% 约 216/289 s。合计：预训练 70 次约 13.8 h（表B 2.4 h、图1 9.9 h、图2 1.4 h），微调 120 次约 6.5 h（表B GraphCL 1.05 h、baseline 1.05 h、Aug. 约 1.7 h（代码未写，按增强开销推算）、图1 2.2 h、图2 0.45 h），**总计约 20 h 单卡单任务时间**。预训练受 CPU 限制（增强在 CPU 上做），并行收益有限（NCI1 3 并行 1.1 倍，COLLAB 2 并行 1.6 倍）；COLLAB 预训练占 8.5 GB 显存 — 下一步：等用户确认；不启动全量

# 移植笔记

## 0. 实际安装的版本
### graphcl（2026-11-28，conda env 路径 `/media/data/conda/dengxin/graphcl`）
| 包 | 版本 |
|---|---|
| python | 3.10.22 |
| torch | 2.5.1+cu124（CUDA 12.4，cuDNN 9.1.0；驱动 580.159.03，RTX 4090） |
| torch_geometric | 2.6.1 |
| torch_scatter / torch_sparse | 2.1.2+pt25cu124 / 0.6.18+pt25cu124（data.pyg.org 预编译包） |
| numpy / scipy | 1.26.4 / 1.15.3 |
| scikit-learn | 1.7.2 |
| networkx | 3.4.2 |
| pandas / matplotlib / seaborn | 2.3.3 / 3.10.9 / 0.13.2 |
| rdkit | 2026.09.2（pip） |
| tensorboardX | 2.6.5 |

- **torch 锁定在 2.5.1，不要升级。** 原因：torch 2.6 起 `torch.load` 默认 `weights_only=True`，各目录用 `torch.load` 读回 pickled 的 PyG `Data`/`(data, slices)`（如 unsupervised_TU/aug.py:73、chem/loader.py）会直接失败。留在 2.5.1 可以避免改这些行（2.5.1 只打印 FutureWarning）。
- PyG 2.6.1 下 `Data.keys` 已经是方法 `keys()`。
- 完整清单：`env_graphcl_freeze.txt`。
- **2026-11-30 追加 torchvision 0.20.1+cu124**（`pip install --no-deps torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124`，与 torch 2.5.1 配套，`--no-deps` 不动 torch）。原因：semisupervised_TU 两个目录的 `datasets.py` 都 `from image_dataset import ImageDataset`，后者顶层 `import torchvision`，不装的话 TU 数据集也无法导入。安装后 torch 仍为 2.5.1+cu124、PyG 2.6.1，`torch.cuda.is_available()` 为 True。

### graphcl-dgl
（到 MNIST/CIFAR10 阶段再搭）

## 1. 阶段0 只读调研结论（2026-11-28）

> PLAN 里写的 `semisupervised_TU/*/aug.py` 不存在：半监督 TU 的增强在 `semisupervised_TU/pre-training/tu_dataset.py`，`finetuning/tu_dataset.py` 里没有增强。

### 1.1 增强实现问答

| 目录 | 两个视图 | 按图 / 按 batch 抽 | random* 抽样 | 强度 |
|---|---|---|---|---|
| unsupervised_TU (`aug.py`, `gsimclr.py`) | **视图1 = 原图**（加了自环），视图2 = 增强图。`TUDataset_aug.get()` 返回 `(data, data_aug)` (aug.py:299) | **按图**：`get(idx)` 每次取样都调 `np.random` (aug.py:249-285) | random2 = randint(2) ∈ {dnodes, subgraph}；random3 = randint(3) ∈ {dnodes, pedges, subgraph}；random4 = randint(4) ∈ {dnodes, pedges, subgraph, mask_nodes}；每图均匀抽 1 种 | **写死**：dnodes 丢 10% 节点 (`int(n/10)`)，pedges 删 10% 边（不加边），mask 10% 节点替换为 N(0.5,0.5) 噪声，subgraph 保留 `int(0.2n)` 个节点左右；无 `--aug_ratio` 参数 |
| semisupervised_TU (`pre-training/tu_dataset.py`, `train_eval.py`) | **两个都增强**：`dataset1.aug=aug1`，`dataset2=deepcopy(dataset1)` 且 `aug=aug2`，同一 shuffle 顺序，两个 DataLoader zip (train_eval.py:214-240) | **按图**：`TUDatasetExt.get()` 每图调 `np.random` (tu_dataset.py:56-136)；两个视图各自独立抽 | random2 = randint(2) ∈ {dropN, subgraph}；random3 = randint(3) ∈ {dropN, subgraph, permE}；random4 = randint(4) ∈ {dropN, subgraph, permE, maskN}；每图每视图独立均匀抽 | `--aug_ratio1/2`，默认 0.2：dropN 删 20% 节点；permE 删 20% 有向边并随机加同样多有向边；maskN 把 20% 节点设为全图均值特征；**subgraph 是"保留" `int(0.2n)+1` 个节点**（≈删 80%） |
| chem (`loader.py`, `pretrain_graphcl.py`) | **两个都增强**（README 命令 `--aug1 random --aug2 random`），结构同上 (pretrain_graphcl.py:75-110) | **按图**：`MoleculeDataset_aug.get()` (loader.py:295-329) | `random` = randint(2) ∈ {dropN, subgraph}（bio 的 `random` = randint(3) ∈ {dropN, subgraph, permE}） | `--aug_ratio1/2` 默认 0.2；语义同半监督 TU；dropN/subgraph 同步删 edge_attr |
| MNIST/CIFAR10 (`pre-training/train/aug.py`) | **两个都增强**：`--aug` 是两字符，`nn`=两视图都 dropN；`o`=原图 (aug.py:16-43) | **按图**，但在训练循环里对每个 batch `dgl.unbatch` 后逐图做 (train_superpixels_graph_classification.py:24-27)；用 python `random` | 训练脚本只用 `aug_double`，增强种类整次运行固定；`aug_random/aug_random3` 存在但没接入 | 写死：n 丢 20% 节点；l 约删 5%+加 5% 有向边；m 20% 节点特征置 0；s 保留 60% 节点；`--drop_percent` 参数**未被使用** |

### 1.2 `--semi_split` 的含义（semisupervised_TU/finetuning/train_eval.py:162-187）
- 外层 `StratifiedKFold(10, random_state=12345)` 切 10 折；`epoch_select='test_max'` 时 val 折 = test 折，训练集 = 其余 9 折（≈90% 数据）。
- 再对训练集做 `StratifiedKFold(semi_split, random_state=12345)`，**只取第一折的那 1/semi_split** 作为有标签训练集。
- 结论：`--semi_split 10` → 训练折的 10%（≈全数据 9%）；`--semi_split 100` → 训练折的 1%（≈全数据 0.9%）。**10↔10%，100↔1%，确认。**
- 有标签子集由固定 random_state 决定，5 个 suffix 用的是同一批标签。
- 附录 E 原文："1% (if there are over 10 samples for each class) and 10% label rate for 5 times, each of which corresponds to a 10-fold evaluation"——这解释了表3 为什么 1% 只有 NCI1/COLLAB/GITHUB。

### 1.3 论文设置 → 数据集增强池（建议，需你确认）
论文 §4 Summary 原文："node dropping and subgraph for biochemical molecules; all for dense social networks; and all except attribute masking for sparse social networks." 对应 README：random2 / random4 / random3。
论文只明确 COLLAB 为 "very dense"、RDT-B 为 "very sparse"；其他社交数据集的稠密/稀疏归类是我按常见平均度推断的（附录表 S3 的 Avg. Degree 列有明显抄错的行，不可用），阶段1 下载数据后用实际 2E/N 复核：

| 类别 | 数据集 | aug |
|---|---|---|
| 生化分子 | NCI1, PROTEINS, DD, MUTAG | random2 |
| 稠密社交 | COLLAB（论文明确）, IMDB-BINARY（推断，平均度≈10） | random4 |
| 稀疏社交 | REDDIT-BINARY（论文明确）, REDDIT-MULTI-5K（推断≈2.3）, GITHUB=`github_stargazers`（推断≈4） | random3 |

其他论文设置：
- 表3 caption："baseline and Aug. represents training from scratch without and with augmentations"；§5 "with augmentation (without contrasting)"。
- 附录 B/E：半监督预训练 100 epoch、lr 0.001（图1/热力图实验）；表3 的 lr 在 {0.01,0.001,0.0001}、epoch 在 {20,…,100} 网格搜索。
- 图4：一边原图（identical），另一边 permE（NCI1、COLLAB）或 maskN（RDT-B、COLLAB），比例 0–20%。
- 附录 C：超像素图"gain from all augmentations except attribute masking"。

### 1.4 各目录旧 API 依赖与移植难点

#### unsupervised_TU（原 PyG 1.6.0；难度：中低）
- `from torch_geometric.data import DataLoader`（gsimclr.py:12, gin.py:8）→ 新版在 `torch_geometric.loader`。DataLoader 要 collate `(data, data_aug)` 元组，PyG 2.x 的 Collater 对 Sequence 按位置 zip，预计可用，需冒烟验证。
- `aug.py` 自己写了 `process()` / `get()` / `get_num_feature()`，依赖 1.x 内部实现：
  - `read_tu_data` 在 2.x 返回 `(data, slices, sizes)` 三元组（aug.py:165 解包两个会报错）
  - `self.data.keys` 在 PyG≥2.4 变为方法 `keys()`（aug.py:188, 209）
  - `self.data.__num_nodes__`（2.x 无此属性，hasattr 为 False，无害）；`__cat_dim__(key, item)` 签名可用
  - `self.data` → `_data` 弃用警告
- `url` 指向已失效的 `ls11-www.cs.tu-dortmund.de`（aug.py:61）。可手动把 raw 文件放到 `data/<DS>/<DS>/raw/`，不改代码。
- 已有 processed 文件若来自旧版 PyG 不能复用；torch≥2.6 的 `torch.load` 默认 `weights_only=True`，加载 pickled Data 会失败（aug.py:73）。
- 额外依赖：sklearn、seaborn、pandas、matplotlib、tqdm。
- 训练/评估协议（保持原样）：go.sh 5 seed，lr 0.01，3 层 GIN，hidden 32，20 epoch，batch 128，T=0.2；第 10、20 epoch 各做一次 SVC（GridSearch C∈{1e-3..1e3}，10 折）；结果以 JSON 追加到 `logs/log_<DS>_<aug>`。

#### semisupervised_TU（原 torch 1.4 + PyG 1.1.0；难度：中，API 断点最多）
- `add_self_loops` 在 1.1 只返回 edge_index，≥1.3 返回 `(edge_index, weight)` 元组：`gcn_conv.py:83`、`feature_expansion.py` 的 `norm()` 会把元组当 edge_index。
- `FeatureExpander.__init__`: `super().__init__('add', 'source_to_target')`（feature_expansion.py:27），2.x 的 `flow` 只能用关键字传。
- `from torch_scatter import scatter_add`（gcn_conv.py、feature_expansion.py）：需要装 torch_scatter，或改用 `torch_geometric.utils.scatter`。
- `from torch_geometric.data import DataLoader, DenseDataLoader`（两个 train_eval.py:9）。
- `TUDatasetExt.get()` 重写（pre-training/tu_dataset.py:56-72）：同上，`keys` 和 `__num_nodes__` 有变化。
- **语义陷阱1**：finetuning `k_fold` 里的 `dataset[idx_train].data.y`（finetuning/train_eval.py:181）。1.x 的子集会重新 collate，`.data.y` 就是子集的 y；2.x 的子集共享完整存储，`.data.y` 是全量 y，会与 X 长度不一致而报错。改法要保证"取子集的 y、顺序一致"。
- **语义陷阱2**：`dataset.shuffle()`。1.x 是重新 collate 出的独立副本，2.x 是共享存储的索引视图。`mask_nodes` 原地写 `data.x[idx_mask]=...`（tu_dataset.py:278），在 2.x 下 dataset1 那一侧会写回原数据集，污染跨 epoch 累积。移植时必须保留 1.x 的"每 epoch 独立副本"语义（例如在 get 里对切片 clone），并作为一条改动记录。
- `TUDatasetExt.url` 同样已失效；`nx.pagerank_numpy` 在 networkx≥3 已删除（只在 feat_str 含 `cent` 时调用，默认不用）；`torch.tensor(tensor)` 只会警告。
- 特征：ResGCN 用 `deg+odeg100`（REDDIT、DD 用 `odeg10`），processed 文件名为 `data_<feat>.pt`。
- 协议（保持原样）：
  - 预训练：用**全部图**（fold 循环第一次就 break），100 epoch，每 20 epoch 存 `models/<DS>_<a1>_<r1>_<a2>_<r2>_<ep>_<lr>_<suffix>.pt`；loss 追加到 `logs/<DS>_<a1>_<r1>_<a2>_<r2>_cl_log`，文件名不含 suffix，5 次运行写在同一个文件里。
  - 微调：**总是**加载预训练模型（train_eval.py:97）。10 折，100 epoch，lr 0.001。`test_max` 取"10 折平均测试准确率最高的 epoch"。结果追加到 `logs/cl_<DS>_log_<semi_split>`，格式为 `aug1 aug2: acc std`，行内没有 ratio 和 suffix。
  - **全目录没有任何随机种子设置**，suffix 只是运行编号。

#### transferLearning_MoleculeNet_PPI/chem（原 torch 1.0.1 + PyG 1.0.3 + rdkit 2019；难度：中高）
- `MessagePassing.propagate(self.aggr, edge_index, ...)` 是旧签名（model.py:49,101,148,196）。2.x 写成 `propagate(edge_index, ...)`，aggr 放进 `super().__init__(aggr=...)`。
- `add_self_loops` 返回元组（model.py:39,87,137,184）。
- `data.cat_dim(key, item)`（loader.py:299 及 `MoleculeDataset.get`）→ `__cat_dim__`；`self.data.keys` 同上。
- `torch_scatter`、`torch_geometric.data.DataLoader`、`GlobalAttention`（2.x 已弃用，但仍存在）。
- `batch.py` / `dataloader.py`（BatchMasking 等）只给其它基线用，GraphCL 路径不经过。
- 数据：snap pretrain-gnns 的 chem_dataset.zip 里带有旧版 PyG 生成的 `processed/geometric_data_processed.pt`。新版不能直接用，需要用 rdkit 从 raw 重新 process；ZINC 200 万分子耗时较长。不删原目录，具体怎么处理见 §4 第5条。
- `torch.load` 的 weights_only 问题同上；需要装 tensorboardX；rdkit 新版本 `GetMorganFingerprintAsBitVect` 会报弃用警告。
- 官方 checkpoint `models_graphcl/graphcl_80.pth`（以及 20/40/60）是 torch 1.0.1 的旧序列化格式，新版 torch 应能加载，阶段C-2 验证 strict load。
- **覆盖风险**：`pretrain_graphcl.py:177` 把模型存到 `./models_graphcl/graphcl_<ep>.pth`，**会覆盖仓库自带的官方 checkpoint**。自己预训练前必须先备份官方文件。
- 协议（保持原样）：
  - 预训练：`range(1, epochs)`，实际跑 99 个 epoch；batch 256，lr 1e-3，5 层 GIN，emb 300，mean pool，T=0.1，seed 0，num_workers 8。
  - 微调：finetune.sh 用 scaffold 划分，runseed 0–9，100 epoch。`result.log` 记录的是**最后一个 epoch** 的 test ROC-AUC（finetune.py:217）。

#### semisupervised_MNIST_CIFAR10（原 DGL 0.4.x + benchmarking-gnns；难度：高）
- DGL 旧 API：
  - `dgl.DGLGraph()` + `add_nodes/add_edges` 逐步构图
  - `fn.copy_src`（新版已删，改为 `copy_u`；只在 gcn/graphsage 层使用，GIN 用的是 `copy_u`）
  - `dgl.transform.add_self_loop`、`dgl.backend.zerocopy_to_numpy`、`batch_num_nodes`（属性→方法）
  - `aug_drop_add_link` 中 `edge_ids(u,v)` 后接 `.size(0)` / `.item()`。新版 DGL 对标量返回 0 维张量，边不存在时会报错。
- 数据：benchmarking-gnns 的 `MNIST.pkl`/`CIFAR10.pkl` 里是用旧 DGL pickle 的图，新 DGL 可能无法反序列化，需要从原始超像素 pkl 重新生成（数据准备工作，不涉及算法）。
- `ReduceLROnPlateau(verbose=True)` 在新版 torch 已弃用或删除。
- 预训练（GIN = `--config 1`）：80 epoch，temp 0.5。loss 是对称 InfoNCE（行、列 LogSoftmax，**分母包含正样本**，与 TU 版的写法不同）。checkpoint 存到 `pre-training/001_contrastive_models/<DS>/<aug>_head/<MODEL>/epoch_N.pkl`，只保留最近 2 个。
- 微调：
  - **标签率写死** `training_set_size = 0.1`（finetuning/data/superpixels.py:282），只能跑 10%。
  - 加载路径是 `finetuning/001_contrastive_models/<DS>/<aug_type_list[--aug]>_head/...`，`--aug 0` 对应目录名 `drop_nodes`。预训练存的目录名是 `nn`，而且工作目录不同，**路径对不上**，需要复制或软链 checkpoint（不改代码）。
  - `glob(...)[-1]` 不排序，可能取到倒数第二个 epoch。
  - 读 config 跑 1000 epoch，lr 降到 min_lr 时提前停止，报告最终的 "Test Accuracy"。

### 1.5 表B 的 baseline / Aug. 没有现成入口
- `finetuning/main_cl.py` 和 `main.py` 都会无条件 `load_state_dict(torch.load(model_PATH))`。`main.py` 是 GAE/Infomax 用的，路径指向 `../../gfn-*`，仓库里没有这些文件。
- 仓库中**没有**"从零训练（baseline）"和"只增强不对比（Aug.）"的入口，要实现必须新增代码。由你决定，见 §4。
- MNIST 微调不加 `--load_model` 时会打印 "Test baseline!"，即从零训练，所以 MNIST 有 baseline 入口；Aug. 同样没有。

## 2. 改动记录
| 文件 | 原写法 | 新写法 | 原因 |
|---|---|---|---|
| unsupervised_TU/aug.py:165 (`process`) | `self.data, self.slices = read_tu_data(self.raw_dir, self.name)` | `self.data, self.slices, _ = read_tu_data(self.raw_dir, self.name)` | PyG 2.x 的 `read_tu_data` 多返回 `sizes`。**不影响语义**：已对比 1.6.0 与 2.6.1 源码，x/edge_index/edge_attr/y 的构造相同 |
| unsupervised_TU/aug.py:188, 211 (`get_num_feature`, `get`) | `for key in self.data.keys:` | `for key in self.data.keys():` | PyG 2.x 中 `keys` 变为方法。**不影响语义** |
| unsupervised_TU/aug.py 同上两处循环体首行 | （无） | `if key not in self.slices:` / `continue` | PyG 2.x 对无节点特征的数据集会在 data 中多存一个总数 `num_nodes` 键（无切片），`get()` 会 KeyError；1.6 无此键。跳过后被切的键与 1.6 相同。**不影响语义** |
| unsupervised_TU/aug.py:185-186, 206-207 | `hasattr(self.data, '__num_nodes__')` / `self.data.__num_nodes__[idx]`（get_num_feature 中为 `[0]`） | `hasattr(self.data, '_num_nodes')` / `self.data._num_nodes[idx]` | 1.6 存每图节点数的属性 `__num_nodes__` 在 2.x 改名为 `_num_nodes`（仅 x 为 None 时存）。**为保持 1.6 语义而改**：不改不报错，但 get() 不再显式设置每图节点数。有 x 的数据集两版本本就相同 |

**不改的（unsupervised_TU）**：`from torch_geometric.data import DataLoader`（2.6 仍是可用的弃用别名；按位置 collate `(data, data_aug)` 与 1.6 相同）；失效下载地址（改为手动从 `https://www.chrsmrrs.com/graphkerneldatasets/<DS>.zip` 解压到 `unsupervised_TU/data/<DS>/<DS>/raw/`）；`torch.load`（torch 2.5.1）；`dataset.shuffle()`（1.6 也是共享存储的视图，且本目录增强都作用在 deepcopy 上）。

**核对（2026-11-28）**：
- 无节点特征的数据集，PyG 2.6 记录的每图真实节点数 `_num_nodes` 与原代码由 edge_index 推出的 x 行数逐图比较：IMDB-BINARY 1000/1000、REDDIT-BINARY 2000/2000、COLLAB 5000/5000、REDDIT-MULTI-5K 4999/4999 **全部一致**，§3 第5条在这四个数据集上不实际触发。
- 2E/N 复核 §1.3 映射：MUTAG 2.21、NCI1 2.16、PROTEINS 3.73、DD 5.03、COLLAB 65.97、IMDB-BINARY 9.76、REDDIT-BINARY 2.32、REDDIT-MULTI-5K 2.34 → COLLAB/IMDB-B 稠密（random4），REDDIT-B/M5K 稀疏（random3），映射成立。

### chem（transferLearning_MoleculeNet_PPI/chem，2026-11-28 用户确认后改入仓库）
| 文件 | 原写法 | 新写法 | 原因 |
|---|---|---|---|
| chem/model.py:27, 61, 109, 170（GINConv/GCNConv/GATConv/GraphSAGEConv `__init__`） | `super(X, self).__init__()` | `super(X, self).__init__(aggr=aggr, flow='target_to_source', node_dim=0)` | PyG 2.x 的聚合方式必须在 `__init__` 里传（之后再赋 `self.aggr` 不起作用，GraphSAGE 会从 mean 变成 add）。PyG 1.0.3 源码（message_passing.py）中 `x_i=x[edge_index[0]]`、`x_j=x[edge_index[1]]`，scatter 到 `edge_index[0]`、沿第 0 维，对应 2.x 的 `flow='target_to_source', node_dim=0`。**不影响语义**：tests/chem/check_model.py 在非对称图上与按 1.0.3 写的参考实现比较，4 个 Conv 的 max\|diff\| 都是 0 |
| chem/model.py:39, 87, 137, 184 | `edge_index = add_self_loops(edge_index, num_nodes = x.size(0))` | 末尾加 `[0]` | 2.x 返回 `(edge_index, edge_attr)`。两个版本都是把 N 个自环接在末尾、不去掉已有自环，自环属性 `[4, 0]` 的拼接位置不变。**不影响语义** |
| chem/model.py:49, 101, 148, 196 | `self.propagate(self.aggr, edge_index, ...)` | `self.propagate(edge_index, ...)` | 2.x 签名不再接收 aggr（已移到 `__init__`）。**不影响语义** |
| chem/loader.py:297, 897（`MoleculeDataset_aug.get`、`MoleculeDataset.get`） | `for key in self.data.keys:` | `for key in self.data.keys():` | 2.x 中 `keys` 变为方法。**不影响语义** |
| chem/loader.py:300, 900 | `s[data.cat_dim(key, item)]` | `s[data.__cat_dim__(key, item)]` | 2.x 改名。两版对 `edge_index` 返回 -1，对 x/edge_attr/y/id/fold 返回 0。**不影响语义** |
| chem/splitters.py:18（`generate_scaffold`） | 直接 `MurckoScaffold.MurckoScaffoldSmiles(smiles=..., includeChirality=...)` | 原调用外包 `try`；仅抛 `ValueError` 时用 `MolFromSmiles(sanitize=False)` + 去掉 `SANITIZE_PROPERTIES` 的 Sanitize，再按 rdkit `GetScaffoldForMol` 的同样步骤（`MurckoDecompose` → `UpdatePropertyCache(strict=False)` → `GetSymmSSSR` → `MolToSmiles(isomericSmiles=...)`）计算 | 新 rdkit 价态检查更严，tox21（8 个）和 hiv（7 个）中含 Al/B/Ge 的 SMILES 无法解析，scaffold_split 直接报错。新 rdkit 能解析的分子（tox21 7823、hiv 41120）兜底路径与原路径骨架完全一致。**已知残余差异**：影响 tox21/hiv 共 15 个分子的 scaffold 分组（6 个无环→空骨架组；8 个为独有骨架；tox21 idx 5538 并入一个 4 分子的组），旧 rdkit 下的分组无法验证 |
| 新增 tools/convert_chem_processed.py | — | 把 `dataset/<DS>/processed_old/geometric_data_processed.pt`（PyG 1.0.3 序列化）转成 2.x 可读的 `processed/`，原样复制 smiles.csv | 见 §4 第9条。用桩类反序列化旧 Data，丢弃值为 None 的属性（1.0.3 的 keys 本来也不含），张量和 slices 原样保存。不调用 rdkit。已转换 zinc_standard_agent 和 8 个下游数据集（日志 runs/chem_convert/convert.log），图数与原文件一致 |

**不改的（chem）**：`from torch_geometric.data import DataLoader`（2.6 仍是可用的弃用别名）；`GlobalAttention`（2.6 仍可导入，GraphCL 不用）；`torch.load`（torch 2.5.1）；`GetMorganFingerprintAsBitVect`（只有弃用警告）；loader.py 的 process()（按 §4 第9条不再运行，其中 sider 的 `labels.value` 笔误、None 分子、DATIVE 键在新 rdkit 下报错的问题都保持原样）；`dataset.shuffle()`/`dataset[idx]`（2.x 是索引视图，1.0.3 会重新 collate，但都通过同一个 `get()` 取数，增强都是对新张量重新赋值，不是原地修改，结果相同）。

## 3. 疑似问题（按规则不修，等你决定）
1. **subgraph 邻居集合不扩张**：`idx_neigh.union(...)` 结果没有赋值回去，"随机游走"退化为"起点 + 其 1 跳邻居"。见 unsupervised_TU/aug.py:371、semisupervised_TU/pre-training/tu_dataset.py:251、chem/loader.py 的 subgraph。上游 commit d5729ee 只修了 bio/loader.py。
2. **增强强度不一致**：unsupervised_TU 中 dnodes/pedges/mask 写死为 10%，subgraph 为保留 20%；而论文说默认 0.2。在 TU、chem 中，subgraph 的 ratio 含义是"保留比例"，dropN 的 ratio 含义是"丢弃比例"。
3. unsupervised_TU 的 pedges 只删边不加边（`idx_add` 算出来但没用上，aug.py:338-345）。
4. unsupervised_TU `get()` 的自环：`node_num = edge_index.max()` 没有 +1，最后一个节点不加自环（aug.py:227-229）。另外原图视图带自环；增强视图在 dnodes/subgraph/random* 时被去掉自环（gsimclr.py:224），pedges/mask_nodes 时不去，两视图不对称。
5. unsupervised_TU 对非生化数据集把 x 置为全 1，`slices['x']` 用 edge_index 推出来，末尾的孤立节点会被漏掉（aug.py:80-94）。
6. 半监督 TU 的 permE 加入的随机边是单向的，可能有自环或重复边；maskN 用的是均值特征，unsupervised 用的是 N(0.5,0.5) 噪声，MNIST 用的是 0，三者不同。
7. chem 的 `permute_edges` 不更新 edge_attr，`mask_nodes` 对 Long 型 x 求 mean 会报错。这两个都不在 `random` 里，不影响表C。
8. **（待阶段1验证）chem 两个视图可能相同**：两个 DataLoader 都用 `num_workers=8`，增强用的是 `np.random`。旧版 torch（1.0.1）的 worker 不重设 numpy 种子：两个 loader 的 worker 从同一个父进程状态 fork，处理相同的 batch 序列，可能得到完全相同的增强，并且每个 epoch 重复。据我所知新版 torch（≥1.9）会给 worker 设 numpy 种子，那么移植后两个视图会不同，即**新旧环境语义不一致**。这个结论基于我对 torch 内部的记忆，未实测。阶段C 可以用 1 个 batch 比较 batch1/batch2 的节点数来确认。
   - **2026-11-28 实测（新环境）**：tests/chem/two_view_probe.py 照搬 train() 的 loader 构造，在完整 ZINC 上 num_workers=8 和 0 各跑 2 个 epoch，前 16 个 batch 中两视图完全相同的个数都是 0（例如 num_workers=8 epoch0 前 5 个 batch 的节点数，视图1 `[3063, 2977, 3214, 3389, 3175]`，视图2 `[3264, 3038, 3471, 2910, 3054]`；日志 runs/chem_tests/two_view_probe_nw8.log）。**新环境两视图不同**，已确认。旧环境（torch 1.0.1）是否相同仍然只是推断，未实测。
9. 半监督 TU 预训练用了全部图（包括各折测试集），微调用 `test_max` 选 epoch，属于偏乐观的协议。按原样保留，只做记录。
10. 半监督 TU 没有设置任何种子，结果不可严格复现。
11. MNIST `--drop_percent` 参数无效；微调标签率写死 10%。
12. **unsupervised_TU 同一种子不能逐位复现**（2026-11-28 实测）：MUTAG/random2/seed 0，冒烟测试 ep20 为 `0.861111111111111 0.8994152046783626`，全量 go.sh 中同一命令 ep20 为 `0.8502923976608188 0.84093567251462`。原因在原代码：GIN 的 GPU scatter 聚合是非确定性的；`evaluate_embedding` 的 `StratifiedKFold(random_state=None)` 和 val 划分用的是训练结束后的全局 numpy 状态，训练中 np.random 的调用次数又依赖增强结果。按规则不修，报告以 5 个种子的均值 ± 标准差为准。

13. 半监督 TU `pre-training/tu_dataset.py` 的 `TUDatasetExt.__init__` 接收 `aug`/`aug_ratio` 参数但直接写死为 `"none"`/`None`（实际增强由 train() 每个 epoch 设置，无影响）。
14. 半监督 TU 的 GCNConv 在 `edge_norm=False` 时，PyG 1.1.0 的输出行数 = 最大目标下标 + 1，尾部没有入边的节点会被丢掉；新版输出全部 N 行。默认 `--edge_norm True`，ResGCN 不走这个分支，只做记录（tests 中有对照）。
15. 半监督 TU 的结果文件不带 suffix/ratio：微调 `logs/cl_<DS>_log_<split>` 每行只有 `aug1 aug2: acc std`，预训练 `logs/<DS>_<a1>_<r1>_<a2>_<r2>_cl_log` 不含 suffix，并发运行时追加到同一个文件，无法区分是哪次运行。图2 的 5 个比例在微调日志里都是 `none permE: ...`。汇总时改用每次运行单独的 stdout 日志（`runs/<实验>/...log` 里的 `mid-result: ... test_acc=xx.xx ± x.xx` 行），不改代码。
   - 2026-12-03 全量运行方式（不改代码）：tools/semi_queue.py 让每个任务在自己的 `runs/<实验>/<任务名>/work/` 下运行（`python <仓库>/semisupervised_TU/.../main*.py`，cwd = work/pre-training 或 work/finetuning，`data` 软链接到仓库数据目录），原代码的 `logs/`、`models/` 相对路径因此落在各任务自己的目录里，互不交错；stdout 单独存为 `stdout.log`。图2 比例 0.2 与图1 (none, permE) 的 checkpoint 文件名相同，也由此隔开。

## 4. 决定（2026-11-28 已确认）
1. **表B baseline / Aug.**：都新增（**新增代码**，不属于移植改动）。baseline = `finetuning/main_cl.py` 加 `--from_scratch`，跳过 `load_state_dict`；Aug. = 从零训练 + 对训练集做增强，增强池同 GraphCL。**暂不实现，到表B 阶段再做。**
2. **数据集 → random2/3/4 映射**：同意 §1.3。下载数据后用实际 2E/N 复核。
3. **表B lr / model_epoch**：先用默认 lr=0.001、model_epoch=100，不做网格搜索。
4. **MNIST/CIFAR10 1% 标签**：暂缓。
5. ~~**chem 数据**：同意把下载包里的 `processed/` 移到 `processed_old/`（不删），再重新 process。~~ **已被第9条取代**（`processed/` → `processed_old/` 的改名仍然保留）。
6. **chem 两视图语义（§3 第8条）**：主实验按新环境语义跑，阶段C 实测验证。
7. **§3 的疑似问题一律不修。**
8. **表A 报告口径**（2026-11-28 确认）：
   - **主结果**：每个种子取第 20 个 epoch（最后一次评估）的 `svc_test_acc`（CSV 中 metric=`svc_test_acc_ep20`），报告 5 个种子的均值 ± 标准差。
   - **敏感性分析（附列）**："按 val 选 epoch"：每个种子在 gsimclr.py 实际评估过的两个 epoch（10、20）中，取 `svc_val_acc` 较高的那个 epoch 的 `svc_test_acc`；val 相等时取 ep20。再对 5 个种子求均值 ± 标准差。
   - 说明：`svc_val_acc` 来自 evaluate_embedding.py:150-153，在每折训练集内随机抽一个和测试折等大的子集作 val 重新做 GridSearch+SVC，与测试折不重叠，所以可以用来选 epoch。候选 epoch 只有 10 和 20 两个（log_interval=10，第 0 个 epoch 的评估在原代码中被注释掉），不为此新增评估点。
   - 两列都只在 analysis.ipynb 里由 results/tableA.csv 计算，不改训练代码。
   - 2026-11-28 补充确认：val 相等时取 ep20。
9. **chem 数据改用转换方案**（2026-11-28，取代第5条）：用 tools/convert_chem_processed.py 把 `processed_old/` 原样转换为 PyG 2.x 格式，不用新 rdkit 重新 process。理由：保留论文使用的原始数据；新 rdkit（2026.09）重新 process 会改变数据集本身（tox21/hiv/clintox/sider 报错；toxcast 8579≠8576；bbbp 15/2039、bace 4/1513、muv 17/93087、ZINC 前 10 万中 11 个分子的边属性不同）。
10. **splitters.py 兜底改动同意**，在 §2 注明为已知残余差异（tox21/hiv 15 个分子的 scaffold 分组，旧 rdkit 下无法验证）。chem 改动 1–6 全部同意。
11. **表C 去掉 hiv 和 muv**（2026-11-28 22:58，用户决定）：理由是算力有限（并行时 muv 约 182 s/epoch，10 runseed × 100 epoch 估计约 50 h；hiv 约 18–20 h）。表C 只报 BBBP、Tox21、ToxCast、SIDER、ClinTox、BACE 6 个数据集；No Pre-Train、官方 graphcl_80、自训模型的微调都只跑这 6 个。已启动的 4 个任务（tmux tableC_ft 的 nopr_hiv/nopr_muv/grap_hiv/grap_muv）在 22:58:24 停止，停止时都还在 runseed 0（hiv 43/44 epoch，muv 19/19 epoch），result.log 没有记录；run.log 保留在 runs/tableC_ft/<method>/{hiv,muv}/，并写了 run.stopped 标记。报告中表C 的平均值只按这 6 个数据集计算。

12. **表B baseline / Aug. 的实现**（2026-11-30 用户确认）：baseline = `main_cl.py --from_scratch`，结果写 `logs/scratch_<DS>_log_<split>`；Aug. = 从零训练 + 只对训练集增强，增强池与 GraphCL 相同、不含"不增强"，验证/测试不增强。**Aug. 是本项目的设计，论文没有给出实现。** 先写测试证明同种子下与 pre-training `get()` 输出一致，再用于实验。见 §7。
13. **semisupervised_TU 移植改动 1–8 全部同意**（2026-11-30），测试放 `tests/semisupervised_TU/`，raw 用软链接。
14. **图2 用 1% 标签**（2026-11-30 用户确认）；以后加做 maskN × RDT-B 时参考线对应 10% 标签。
15. **半监督结果的三处偏差都不补跑**（2026-12-03 用户决定；数字见 PROGRESS 12-03 "半监督汇总"）：
   1. **GraphCL 4 项全部低于论文**：NCI1 1% 62.37 vs 62.55（−0.18）、NCI1 10% 74.34 vs 74.63（−0.29）、COLLAB 1% 62.20 vs 64.57（−2.37）、COLLAB 10% 73.55 vs 74.23（−0.68）。用户推测的原因：论文表3 对预训练 lr ∈ {0.01, 0.001, 0.0001}、epoch ∈ {20,…,100} 做了网格搜索（§1.3 附录 B/E），本项目按第3条只用默认 lr=0.001、model_epoch=100；三种方法中只有 GraphCL 有预训练这一步，所以只影响 GraphCL（baseline 4 项与论文差 −0.44～+0.05）。未做实验验证。附注：Aug. 也与论文有偏差（NCI1 −0.71/−0.75、COLLAB 1% +2.37、COLLAB 10% +0.40），但 Aug. 的实现是本项目的设计（第12条），与论文不是同一实现。
   2. **COLLAB 10% GraphCL（73.55±0.30）低于 Aug.（74.59±0.12）**：用户判断两者差距在噪声范围内，论文中两者只差 0.04（74.23 vs 74.19）。数据记录：本项目差 1.04，5 个 suffix 的取值区间不重叠（GraphCL 73.26–73.98，Aug. 74.40–74.72）。
   3. **图1、图2 每格只跑 1 次**：同一配置的两次运行（图1 (none, permE) 与图2 比例 0.2）相差 2.65（NCI1 60.56 vs 57.91）和 3.04（COLLAB 60.46 vs 57.42），即约 2.7–3.0 个点，作为单格噪声的估计写进 analysis.ipynb 的讨论。

## 5. 论文基线核对：热力图/强度曲线的"从零训练"基线（2026-11-30）
来源：arXiv:2010.13902v3 PDF（12 页），用 `pdftotext -layout` 抽取表3，并把第 7 页渲染成图片核对图4。

**表3 baseline 行原文**（列顺序：NCI1, PROTEINS, DD, COLLAB, RDT-B, RDT-M5K, GITHUB, MNIST, CIFAR10）：
```
     1% baseline     60.72±0.45        -            -        57.46±0.25        -            -         54.25±0.22     60.39±1.95    27.36±0.75
     10% baseline    73.72±0.24   70.40±1.54   73.56±0.41    73.71±0.27   86.63±0.27   51.33±0.44     60.87±0.17     79.71±0.65    35.78±0.81
```

**图注原文**：这四个数字出现在**论文 Figure 2**（增强配对热力图，即本项目的"图1"）的图注，不在 Figure 4（本项目的"图2"）的图注里：
> Figure 2: Semi-supervised learning accuracy gain (%) when contrasting different augmentation pairs, compared to training from scratch, under four datasets: NCI1, PROTEINS, COLLAB, and RDT-B. … The baseline training-from-scratch accuracies are 60.72%, 70.40%, 57.46%, 86.63% for the four datasets respectively.

| 图注数字 | 数据集 | 在表3 中的位置 | 标签率 |
|---|---|---|---|
| 60.72 | NCI1 | 1% baseline | **1%** |
| 70.40 | PROTEINS | 10% baseline（PROTEINS 没有 1% 行） | **10%** |
| 57.46 | COLLAB | 1% baseline | **1%** |
| 86.63 | RDT-B | 10% baseline（RDT-B 没有 1% 行） | **10%** |

四个数字都能在表3 的 baseline 行中找到唯一匹配（NCI1 10% 为 73.72、COLLAB 10% 为 73.71，都对不上图注）。

**Figure 4（本项目"图2"）**：图注只有"Performance versus augmentation strength…"，没有给出数字。把第 7 页渲染成图片后读出各子图的 "Train from scratch" 虚线：NCI1 约 60.7（y 轴 56–62）、COLLAB 约 57.5（y 轴 52–62）、RDT-B 约 86.6（y 轴 85–90）、COLLAB(maskN) 约 57.5。与上表的 1%/1%/10%/1% 一致。

**结论**：
1. 论文热力图中，NCI1 和 COLLAB 用 1% 标签（`--semi_split 100`），PROTEINS 和 RDT-B 用 10%（`--semi_split 10`）。最小版图1 用 NCI1+COLLAB 1%，与论文一致。
2. 论文强度曲线 permE × {NCI1, COLLAB} 也是 1% 标签（参考线与 1% baseline 一致），最小版图2 用 `--semi_split 100`。以后补 maskN × RDT-B 时用 10%。
3. 图1/图2 的参考线直接用表B 的 1% baseline（5 个 suffix 的均值），与论文做法一致。
4. 附带发现：论文图4 中 NCI1 的 permE 曲线在 0–20% 全部**低于**从零训练（约 58–59.5 vs 60.72），复现时如果出现同样的情况，属于正常现象。

## 6. semisupervised_TU 移植改动清单（2026-11-30 scratchpad 试跑通过；**2026-11-30 用户确认 1–8 全部同意，已改入仓库**，与 scratchpad 测试版本逐字节相同）
参考实现 = 原代码一行不改 + PyG 1.1.0 源码（`pip download torch_geometric==1.1.0`）。测试在 `tests/semisupervised_TU/`（`setup_ref.sh` 建参考环境，`run_all.sh` 跑全部，日志 `runs/semiTU_tests/`）。
raw 数据：`semisupervised_TU/{pre-training,finetuning}/data/{NCI1,COLLAB}/<DS>/raw` 是指向 `unsupervised_TU/data/<DS>/<DS>/raw` 的相对软链接（用户同意）；`pre-training/models/` 加入 .gitignore。

| # | 文件 | 原写法 | 新写法 | 原因 | 是否影响语义 |
|---|---|---|---|---|---|
| 1 | pre-training/tu_dataset.py:49-50、finetuning/tu_dataset.py:46-47（`TUDatasetExt.__init__`） | `super().__init__(root, name, transform, pre_transform, pre_filter, use_node_attr)` | 最后一个参数改为 `use_node_attr=use_node_attr` | PyG 2.x 的 `TUDataset.__init__` 第 6 个位置参数是 `force_reload`：不改的话 `use_node_attr=True` 会变成"每次都重新处理"（并发运行时会互相覆盖 processed 文件），而 `use_node_attr` 取默认 False，带连续节点属性的数据集（PROTEINS 等）会被删掉属性列 | 不影响（恢复 1.1.0 行为；NCI1/COLLAB 本身没有节点属性，测试1 全部相同） |
| 2 | pre-training/、finetuning/feature_expansion.py:27 | `super().__init__('add', 'source_to_target')` | `super().__init__('add', flow='source_to_target')` | 2.x 的 flow 只能用关键字传 | 不影响（1.1.0 与 2.x 的 source_to_target 都是 x_j=x[edge_index[0]]、聚合到 edge_index[1]；AK=1/3 时与 1.1.0 max\|diff\|=0） |
| 3 | pre-training/、finetuning/feature_expansion.py:155（`norm`） | `edge_index = add_self_loops(edge_index, num_nodes=num_nodes)` | 末尾加 `[0]` | 2.x 返回 `(edge_index, edge_attr)` | 不影响（两版都把 N 个自环接在末尾；`deg+odeg100` 下 AK=0，这段不执行，测试用 AK=1/3 覆盖） |
| 4 | pre-training/、finetuning/gcn_conv.py:82（`GCNConv.norm`） | 同上 | 末尾加 `[0]` | 同上 | 不影响（norm 的 edge_index 和权重与 1.1.0 完全相同；GCNConv/ResGCN 前向、梯度 CPU 上 max\|diff\|=0） |
| 5 | pre-training/tu_dataset.py:63（`get`） | `for key in self.data.keys:` | `for key in self.data.keys():` | 2.x `keys` 变为方法 | 不影响 |
| 6 | pre-training/tu_dataset.py:64（`get` 循环体首行） | （无） | `if key not in self.slices: continue` | 2.6 对没有节点特征的数据集（COLLAB 等），`read_tu_data` 的结果里多一个没有切片的 `num_nodes` 键，处理时 `self.slices[key]` 会 KeyError。1.1.0 没有这个键 | 不影响（跳过后被切的键与 1.1.0 相同；`hasattr(self.data, '__num_nodes__')` 那两行保持原样，1.1.0 和 2.x 下都是 False） |
| 7 | pre-training/tu_dataset.py:72（`get`，**语义陷阱2**） | `data[key] = item[s]` | `data[key] = item[s].clone() if torch.is_tensor(item) else item[s]` | 1.1.0 的 `dataset.shuffle()` 用 `collate([self.get(i) ...])` 生成独立副本，`mask_nodes` 原地写 `data.x[idx_mask] = token` 只改到这一 epoch 的副本；2.x 的 `shuffle()` 是共享存储的索引视图，`get()` 切出来的是原数据集的视图，maskN 会写回原数据集，跨 epoch 累积 | **为保持 1.1.0 语义而改**。测试4：去掉 clone 时 maskN/random4 在 epoch 1 后原数据集 x 被改写，从 epoch 2 起每个 batch 都与 1.1.0 不同；加上 clone 后 6 个增强组合（NCI1 ×4、COLLAB ×2）每个 epoch 每个 batch 与 1.1.0 完全相同 |
| 8 | finetuning/train_eval.py:181（`k_fold`，**语义陷阱1**） | `skf_semi.split(..., dataset[idx_train].data.y)` | `skf_semi.split(..., dataset.data.y[idx_train])` | 1.1.0 的 `dataset[idx]` 重新 collate，`.data.y` 就是子集的 y（按 idx 顺序）；2.x 的子集共享存储，`.data.y` 是全量 y（长度 4110），sklearn 报 `ValueError: Found input variables with inconsistent numbers of samples: [100, 4110]` | 不影响（测试3：NCI1/COLLAB × semi_split 10/100，10 折的 train/test/val 下标和子集内容与 1.1.0 全部相同） |

**不改的**：`from torch_geometric.data import DataLoader, DenseDataLoader`（2.6 仍可用的弃用别名，collate 结果与 1.1.0 Batch 逐元素相同）；`from torch_scatter import scatter_add`（已装 torch_scatter 2.1.2，签名兼容）；失效的下载地址（raw 文件手动放到 `<目录>/data/<DS>/<DS>/raw/`，2.x 的 raw_dir 比 1.1.0 多一层 `<DS>`）；`torch.tensor(tensor)`（只警告）；`nx.pagerank_numpy`（只在 feat_str 含 `cent` 时调用，不用）；`torch.load`（torch 2.5.1）；`dataset.data.edge_attr = None`（2.x 仍可用，NCI1/COLLAB 没有边属性）。finetuning 的 `TUDatasetExt` 没有重写 `get()`，用 2.x 自带的，测试1 逐图相同。

## 7. 新增代码（不属于移植；2026-11-30 用户确认设计）
**说明：表B 的 Aug. 的实现是本项目的设计，论文没有给出。** 论文表3 只写了 "baseline and Aug. represents training from scratch without and with augmentations"，§5 写 "with augmentation (without contrasting)"，没有说明增强池、抽样方式、作用于哪些数据。

| 文件 | 新增内容 | 说明 |
|---|---|---|
| finetuning/main_cl.py | `--from_scratch`（store_true）、`--aug_train`（默认 `none`）、`--aug_train_ratio`（默认 0.2）；`--aug_train` 必须和 `--from_scratch` 一起用；from_scratch 时 log_PATH 改为 baseline `logs/scratch_<DS>_log_<split>`、Aug. `logs/scratch_<aug>_<ratio>_<DS>_log_<split>`（行格式仍是原来的 `aug1 aug2: acc std`） | 不加这些参数时行为与原代码相同 |
| finetuning/train_eval.py `cross_validation_with_val_set` | 新增参数 `from_scratch=False, aug_train='none', aug_train_ratio=0.2`；`from_scratch` 时跳过 `load_state_dict`；`aug_train != 'none'` 时把**训练子集**包成 `AugmentedDataset` | 验证集、测试集不变；模型（net_cl.ResGCN）、10 折划分、100 epoch、lr、test_max 选 epoch 全部不变 |
| finetuning/aug_dataset.py（新文件） | `augment()` + `AugmentedDataset` | 增强函数直接从 `pre-training/tu_dataset.py` 加载；分发代码逐字复制自 pre-training `get()`（去掉 wdropN）；每次取图先 clone 再抽一次增强（每个 epoch 重新抽）；增强池与 GraphCL 相同（NCI1 random2、COLLAB random4），**不含"不增强"** |

用法：baseline `python main_cl.py --dataset NCI1 --semi_split 100 --suffix 0 --from_scratch`；Aug. 再加 `--aug_train random2 --aug_train_ratio 0.2`（COLLAB 用 random4）。
等价性测试：`tests/semisupervised_TU/check_aug_dataset.py`（同种子下与 pre-training `get()` 逐图相同，结果见 PROGRESS）。

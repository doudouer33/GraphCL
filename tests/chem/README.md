# chem 移植的等价性测试（报告证据）

都在 `graphcl` 环境下、仓库根目录运行，读仓库里的 chem 代码和 `chem/dataset/*/processed/`（由 tools/convert_chem_processed.py 生成）。输出日志放在 `runs/chem_tests/`。

| 脚本 | 验证什么 | 对应 PORTING_NOTES |
|---|---|---|
| `check_model.py` | 4 个 Conv 与按 PyG 1.0.3 源码手写的参考实现在非对称图上逐元素比较；官方 `graphcl_80.pth` strict load（键名、形状） | §2 chem/model.py |
| `check_flow_control.py` | 对照：切换 flow 后，对称图输出不变、非对称图输出改变，说明上一项测试能检出 flow 错误 | §2 chem/model.py |
| `two_view_probe.py [K] [num_workers]` | 照搬 `pretrain_graphcl.train()` 的 loader 构造，比较两个增强视图是否相同 | §3 第8条 |
| `check_scaffold_fallback.py` | splitters 兜底：能解析的分子与原路径一致；列出走兜底的 15 个分子及其骨架分组 | §2 chem/splitters.py（已知残余差异） |

# semisupervised_TU 移植试跑日志（2026-11-30，scratchpad 副本上跑，仓库代码未改）
**全部不是实验结果**，只用于验证移植和估算耗时。

- `tests/`：与 原代码 + PyG 1.1.0 源码 的等价性测试输出（说明见 PORTING_NOTES §6）
- `smoke/pre_*_ep20.log`：预训练冒烟（`--epochs 20`，suffix 0），每行行首是 unix 时间戳
- `smoke/ft_*_ep5.log`：用上面 ep20 的 checkpoint 微调冒烟（`--model_epoch 20 --epochs 5`，1% 和 10%）
- `smoke/cl_<DS>_log_<split>`、`smoke/*_cl_log`：代码自己写的 logs/ 文件原样复制。注意 `*_cl_log` 不带 suffix，
  timing 探针（suffix 99）的 loss 也追加在同一个文件里（PORTING_NOTES §3 第15条的现象）
- `timing/`：预训练计时探针（每个组合 4–5 epoch，取第 2 个 epoch 起的间隔）；`*_par3_*`/`*_par2_*` 是 3 个 / 2 个同时跑

# 表B 新增代码冒烟测试（2026-11-30，仓库代码，前台运行）——不是实验结果
- `baseline_NCI1_split100_ep5.log`：`main_cl.py --dataset NCI1 --semi_split 100 --suffix 0 --epochs 5 --from_scratch`
- `aug_random2_NCI1_split100_ep5.log`：同上再加 `--aug_train random2 --aug_train_ratio 0.2`
- 每行行首是 unix 时间戳。`scratch_*_log_100` 是代码写的 logs/ 文件，已从 finetuning/logs/ 移到这里，避免混进正式结果。
- 运行时 `semisupervised_TU/pre-training/models/` 为空：如果代码仍去加载预训练模型会直接 FileNotFoundError，两次都没有报错，说明 --from_scratch 生效。

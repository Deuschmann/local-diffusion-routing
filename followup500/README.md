# 50 万参数补充实验

执行 `paper_materials/FOLLOW_UP_EXPERIMENTS.md` 中的三组实验。独立于原 `scale500` 源码，复用其训练、恢复与测试程序；原模型、归档结果和数据保持原样。

当前输出目录：`runs_local/followup500_20261204/`。

三组实验均已完成并发布，见 [完整结果索引](results/2026-12-04/README.md)：[分类质量消融](results/2026-12-04/mass_func/README.md)、[回归质量消融](results/2026-12-04/mass_struct/README.md)、[同宽共享 GINE](results/2026-12-04/shared_gine_func/README.md)、[回归 Dropout × 学习率](results/2026-12-04/sensitivity_struct/README.md)。

本批次调度上限曾由 3 提高至 6 个并行任务，现已全部结束；下面命令展示的是默认的 3 路启动方式。调整并行数只影响资源调度，训练协议不变。

- `baseline_audit.json`：14 个旧实验的协议、初始化、检查点、测试来源和前向等价性核验。
- `memory_profile.json`：训练集中节点最多的 64 个图，两步真实反向传播与优化的显存记录。
- `protocol.json`：固定实验方案、代码与数据哈希、资源设置。
- `progress.json`：当前 GPU、进程、轮次、完成数和失败记录。
- `selection.json`：共享 GINE 的验证集学习率选择；完成 3 次筛选后生成。
- `seals/`：每个完整对照组的测试前检查点锁定。
- `reports/`：各组的逐种子结果、预定配对差值、交互及 95% t 区间；每组测试完成后生成。

新增 32 次 250 轮正式训练及 3 次 80 轮验证集筛选。实验 1 优先，穿插共享 GINE 筛选；随后完成同宽 GINE 和回归敏感性对照。所有条件都汇报。旧组经核验后复用，不重新按测试指标选择。

## 启动与恢复

在项目根目录，使用项目虚拟环境：

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest followup500.test_models -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m followup500.checks audit --output runs_local/followup500_20261204/baseline_audit.json
CUDA_VISIBLE_DEVICES=5 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m followup500.checks profile --output runs_local/followup500_20261204/memory_profile.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m followup500.campaign --max-workers 3
```

先确认没有本批次的调度器或残留子进程，再恢复。已启动后不要重新覆盖核验或显存文件；它们的哈希已进入协议。仅对当前有至少 4096 MiB 空闲显存且利用率不超过 90% 的卡启动新任务，每卡最多一个本批次任务，默认总计最多 3 个。每个进程的 PyTorch 显存分配上限为设备总量的 20%，其余训练配置不变。不会终止其他用户任务或修改驱动。恢复使用每轮保存的模型、优化器和随机状态。

OOM 最多自动重试 3 次并等待 120 秒；其他训练失败记录后继续不依赖失败项的工作。新测试必须等本组所有条件训练完整并锁定，且 GINE 的验证集选择已经锁定。训练不会读取测试张量。报告中的正差值表示改善，回归采用负 MAE；区间只反映固定数据划分上的种子变化，未做多重比较校正。

## 模型约定

- A/B 的真实质量持续递推，但特征融合的源权重和归一化分母均使用均匀源质量产生的替代权重。A/C 均匀池化；B/D 真实终态质量池化。
- 共享 GINE：234 维，内部 MLP 隐宽 540，499875 参数；共享卷积和 ε，8 个独立 BatchNorm，有效 Dropout 为 0。
- 回归敏感性：Dropout 仅作用于反应 MLP 输出与残差相加之间。旧扩散模型配置中的 `dropout=0.1` 未被前向调用，有效值为 0。
- 与旧扩散模型的逐参数初始化、前向和梯度等价性、质量守恒、首步一致性以及因子隔离由 `test_models.py` 检查。

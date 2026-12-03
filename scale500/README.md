# 约 50 万参数 Peptides 实验

本目录包含约 50 万参数实验实现。**全部实验已于北京时间 2026-12-03 09:26 完成**：36 次 80 轮筛选、60 次 250 轮正式训练及测试。[完整报告](results/2026-12-03/REPORT.md)、[原始结果与核验说明](results/2026-12-03/README.md)已归档。旧版 48 维结果保留在原目录；这里不把旧的单种子成绩当作新的五种子结果。

## 2026-12-03 加速修订（已完成实验采用的协议）

用户要求更快完成后，当前执行入口改为 `fast_suite.py`，输出目录为 `runs_local/scale500_fast/`。下文的 250 轮全量调参和统一最后测试是最初协议，保留以解释历史工件。

- 六模型、两任务、约 50 万参数，以及五个正式种子各 250 轮均保留。
- 所有模型/任务都用种子 42、相同三种学习率，各训练 **80 轮**选配置。先锁定所有学习率，再开始测试，避免根据已知测试结果修改后续模型。
- microbatch 从 16 增至 **64**，有效 batch 仍为 128，优化步数、FP32、损失和学习率规则不变。统一提高所有模型的 microbatch；BatchNorm 统计随之改变，旧 microbatch-16 调参不混入新协议选模。
- 每个任务/模型的五个种子完成、检查点锁定后立即测试，输出 `groups/<task>/<model>/REPORT.md`，不等待其他模型训练结束。全矩阵结束仍生成总报告。
- 旧实验目录 `runs_local/scale500_main/` 保留结果、检查点、原协议、源码快照和 `superseded.json`；没有把旧结果改称新协议结果。
- 调参工作量从 36×250=9,000 轮降为 36×80=2,880 轮。较短的调参仍可能错过晚收敛配置，因此本实验只声称等预算有限搜索，不声称找到了各模型最优超参数。
- 64 图批次两轮实测：扩散约 7 秒/轮，GINE 约 7 秒/轮，GatedGCN 约 10 秒/轮，GPS 约 25 秒/轮。运行速度受并发和系统负载影响。每个 worker 的 PyTorch allocator 上限为总显存的 50%；启动前至少需 10GB 空闲显存。

```bash
.venv/bin/python -m scale500.fast_suite \
  --previous runs_local/scale500_main --output runs_local/scale500_fast \
  --microbatch 64 --tuning-epochs 80 --gpus 0 1 2 3 4 5 6 7
```

相同命令可续训。状态在 `campaign_status.json`，正式阶段进度在 `progress.json`，逐组和总报告均只在真实测试完成后生成。`test_fast_suite.py` 检查协议变更的可追溯性和五种子分组测试锁。

## 模型与比较口径

| 标识 | 内容 | 权重共享 | 额外结构编码 |
|---|---|---|---|
| sender | 原固定边权、发送端归一化质量输运，增宽实际计算层 | 8 步共享 | 无 |
| receiver | 同骨架接收端归一化，控制归一化方向 | 8 步共享 | 无 |
| sender_rwse | 发送端扩散加随机游走结构编码 | 8 步共享 | RWSE 1–20 步 |
| gine | PyG GINEConv，8 个独立残差层 | 不共享 | RWSE 1–20 步 |
| gatedgcn | Residual GatedGCN 公式的本项目实现，8 个独立层 | 不共享 | RWSE 1–20 步 |
| gps | PyG GPSConv，GINE 局部传播、4 头全局注意力，8 个独立层 | 不共享 | RWSE 1–20 步 |

按模型实际 trainable parameters 自动选择最大宽度，要求 475,000–500,000，包含输入编码、结构编码、传播和读出。无游离参数凑数。GatedGCN 最后一层不创建未被预测使用的边输出 BatchNorm。各任务精确参数量写入 `protocol.json`。

所有模型使用相同的读出头布局、图大小特征、分类/回归损失。struct 共同使用旧项目的 N/150 读出缩放。扩散使用质量加权池化，其余使用均值池化。原始扩散和 receiver 用于与旧算子及归一化消融对接；`sender_rwse` 对外部基线的比较具有相同的额外结构输入。

这些是统一实验框架下的外部算子复现，**不是原论文整套训练配置的逐项复现**。尤其 `gps` 是 GINE+RWSE 的 PyG GPS 变体，不能将其结果直接标成原论文 GraphGPS+LapPE 的复现成绩。各模型的共享方式、归一化、dropout 行为仍有差别，所以完整模型间差值不能全部归因于一个算子。

来源：

- [PyG 2.7.0 GINEConv](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GINEConv.html)
- [PyG 2.7.0 GPSConv](https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.nn.conv.GPSConv.html)
- [GraphGPS 官方实现](https://github.com/rampasek/GraphGPS)
- [Residual Gated Graph ConvNets 原论文](https://arxiv.org/abs/1711.07553)
- [LRGB 复评代码与配置](https://github.com/toenshoff/LRGB)

## 原始协议（历史记录；本次成绩采用上方修订）

- 数据：Peptides-func / Peptides-struct 官方 10,873 / 2,331 / 2,331 划分。保持官方验证集完整，不沿用旧版去除重复验证图的选择口径。
- 调参：每个模型/任务独立使用种子 42，学习率 0.0003、0.001、0.003，各 250 轮；只用验证集最佳 AP/MAE 选择学习率，同分选较小学习率。此为等预算的有限学习率搜索，不声称穷尽模型的最佳超参数。
- 正式训练：种子 0、1、2、3、4，均从头训练 250 轮；每个种子各自按验证集选检查点。
- AdamW，weight decay 0.0001，5 轮 warmup，cosine 降到初始学习率的 1%，梯度范数裁剪 5。
- 有效 batch 128，microbatch 16，按样本数正确加权梯度累积；尾批不丢弃。BatchNorm 统计作用于 microbatch，梯度累积不等价于 BatchNorm 的 batch 128，这一设置对所有相关模型保持一致。
- 相同种子采用相同每轮图顺序；每轮 85 次 optimizer update。FP32，TF32 关闭，强制 deterministic algorithms，保存 CPU/CUDA/Python/NumPy RNG 与优化器状态以续训。
- 所有 60 次正式训练锁定后才评估测试集。调参和预实验入口不能测试。保存逐图预测、检查点摘要、代码摘要、环境版本和数据摘要。
- 主表报告官方测试；另报去除与 train/val 张量完全相同图的补充测试。该过滤只识别张量精确匹配，不等价于完整的图同构去重。
- 报告 5 种子的均值、样本标准差、基于 t 分布的均值区间；另报同种子配对差值。区间描述固定数据划分下的训练随机性，不涵盖换划分的不确定性，也未做多重比较校正。不能根据单种子峰值宣布显著优于基线。
- 计时来自共享 GPU 环境，保存训练耗时和显存；这些时间不能当作独占硬件的严格速度排名。

两任务 × 六模型 × 三学习率为 36 次调参；两任务 × 六模型 × 五种子为 60 次正式训练。完整矩阵为 96 次 × 250 轮，预实验另计。

## 运行

当前项目 `.venv` 只新增 PyG/SciPy/scikit-learn 等依赖，并只读复用已有 PyTorch 2.10.0+cu128。未修改 GPU 驱动或基础环境。独立复现时安装相同版本；精确版本以运行目录 `protocol.json` 为准。

```bash
# 官方 ZIP 已位于 lrgb_peptides/data/ 时准备缓存和图内 RWSE。
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scale500.data --workers 4

# 数值性质、原实现等价、图间隔离、随机游走解析值和精确续训测试。
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest scale500.test_models -v

# 全量数据的两轮预实验，不评估测试集。
.venv/bin/python -m scale500.suite --stage pilot \
  --output runs_local/scale500_pilot_shared --epochs 2 --gpus 1 3 5 7

# 完整矩阵；再次执行同一命令可续训。
.venv/bin/python -m scale500.suite --stage full \
  --output runs_local/scale500_main --epochs 250 --gpus 1 3 5 7

# 或通过 campaign 入口运行完整矩阵，并在成功后自动生成 REPORT.md。
.venv/bin/python -m scale500.campaign \
  --output runs_local/scale500_main --gpus 1 3 5 7
```

每张指定卡最多一个本实验 worker；启动前需至少 4GB 空闲显存，worker 限制 PyTorch allocator 为总显存的 16%（5060 Ti 上约 2.6GB，CUDA 上下文等开销另计）。在最大 16 图批次上已检查容量；运行时若显存不足会明确失败，不自动更改批次、精度或种子。不会终止其他程序。

每次运行输出 `job.json`、`train.log`、`progress.json`、`latest.pt`、`best.pt`、`complete.json`。全部训练结束产生 `test_seal.json`，测试输出 `test.json`、`predictions.pt`，最后汇总为 `summary.json`。campaign 入口另外保存 `campaign_status.json`，成功后校验原始工件并生成 `REPORT.md`。只有汇总的 `status` 为 `complete`，才代表五种子正式实验完成。

变更源码、数据、训练协议或软件版本时应使用新输出目录，避免混合实验。`runs_local/scale500_pilot` 是最初 microbatch 32 的预实验目录，部分任务在切换资源策略时中断，不计入正式成绩。

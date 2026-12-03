# Local Diffusion Routing

局部扩散路由项目研究共享权重的连续图传播。当前图基准主干使用固定边权、发送端归一化和质量守恒输运。边权从输入图计算一次，更新块跨节点和传播步共享。对照包括同骨架的接收端归一化、PyG GINE，以及早期每步重算边权的动态扩散。

[Agent-服务器认为当前论文需要的十份文件与下载包](paper_materials/agent_server_2026-12-04/README.md) · [架构观点与论文论证链](paper_materials/agent_server_2026-12-04/ARCHITECTURE_AND_PAPER.md)

## 当前结果

约 50 万参数 Peptides 实验已于北京时间 **2026-12-03 09:26** 完成：36 组学习率筛选、60 组正式训练及测试。各正式模型训练 250 轮，以下为五个种子的官方测试均值 ± 样本标准差。

| 模型 | Peptides-func AP ↑ | Peptides-struct MAE ↓ |
|---|---:|---:|
| 发送端 | 0.64009 ± 0.01319 | 0.24717 ± 0.00055 |
| 接收端 | 0.61521 ± 0.02015 | 0.25112 ± 0.00159 |
| 发送端 + RWSE | **0.66522 ± 0.00893** | 0.25198 ± 0.00156 |
| GINE + RWSE | 0.64401 ± 0.00508 | **0.24621 ± 0.00163** |
| GatedGCN + RWSE | 0.65044 ± 0.00491 | 0.24636 ± 0.00122 |
| GPS + RWSE | 0.66103 ± 0.00853 | 0.24878 ± 0.00286 |

分类中发送端 + RWSE 的均值最高；与 GPS 的配对差值为 +0.00418 AP，95% t 区间包含零，不能据此宣称稳定胜出。回归中 GINE 均值最低，发送端加入 RWSE 后退化。外部模型使用独立层，扩散跨步共享；参数范围约 47.7–49.9 万。GPS 是本项目的 PyG GINE+RWSE 变体，并非原论文配置的完整复现。

- [五种子完整测试报告](scale500/results/2026-12-03/REPORT.md) · [结果归档与核验说明](scale500/results/2026-12-03/README.md)
- [模型、训练与复现协议](scale500/README.md) · [机器可读结果](scale500/results/2026-12-03/summary.json)

### 已有小模型与跨数据集结果

| 数据集与指标 | 发送端 | 接收端 | 等参 PyG GINE | 协议 |
|---|---:|---:|---:|---|
| Peptides-func AP ↑ | **0.54655** | 另见归一化对照 | 0.50439 | 48 维，8 步，种子 0，80 轮 |
| Peptides-struct MAE ↓ | **0.25521** | 另见归一化对照 | 0.25954 | 48 维，8 步，种子 0，80 轮 |
| ZINC-12k 官方 MAE ↓ | 0.46703 | 0.52995 | **0.36662** | 48 维，8 步，种子 0/1/2，80 轮 |
| TU D&D 准确率 ↑ | 74.62% | 76.33% | **76.52%** | 48 维，8 步，种子 0/1/2，80 轮 |

当前等参对照中，发送端在 Peptides 上优于 GINE。ZINC 上的发送端优于接收端，GINE 在两个新增基准上总体领先。D&D 的 512+ 节点档两种扩散均为 85.42%，GINE 为 81.25%，该档共 16 张图。

- [Peptides 48 维报告](lrgb_peptides/width_48_01/Peptides_48维扩容实验.md) · [12 步归一化对照](lrgb_peptides/depth12_01/Peptides_12步与归一化对照.md)
- [跨数据集报告](cross_graph_01/跨数据集归一化复现实验.md) · [ZINC 原始成绩](cross_graph_01/runs/zinc/test.json) · [D&D 原始成绩](cross_graph_01/runs/dd/test.json)
- [D&D 部分观测报告](real_sparse_bench/DD真实稀疏图与外部基线_完整实验报告.md) · [技术演进日志](局部扩散路由_技术演进日志.md)

## 服务器运行

源码可以从 GitHub 克隆。离线数据和已有检查点随单独的 `local-diffusion-routing-server.zip` 提供。解压目录包含完整源码，解压后可直接在目录中运行。依赖、数据目录和版本记录见 [服务器运行说明](SERVER.md)。

```bash
python cross_graph_01/run_matrix.py zinc --device cpu
python cross_graph_01/run_matrix.py dd --device cpu
python lrgb_peptides/run_matched_width.py run --task func --device cpu
python lrgb_peptides/run_matched_width.py run --task struct --device cpu
```

可在 NVIDIA 服务器上使用 `--device cuda`。服务器训练默认写入 `runs_local/`。原始报告与逐种子结果留在各自的实验目录。

## 代码索引

| 内容 | 文件 |
|---|---|
| 固定扩散、动态扩散、等参 GINE 的共享模型 | [peptide_models.py](lrgb_peptides/peptide_models.py) |
| 发送端和接收端的匹配实现 | [experiment.py](cross_graph_01/experiment.py) |
| Peptides 48 维匹配模型与读出 | [train_peptides_width.py](lrgb_peptides/train_peptides_width.py) |
| 共享权重连续扩散及稀疏执行 | [联合版本实验](joint_continuous_sparse/当前联合版本_实验汇总.md) |
| 网格路由原型 | [train_digits.py](train_digits.py) |

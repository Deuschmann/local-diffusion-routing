# Local Diffusion Routing

局部扩散路由项目研究共享权重的连续图传播。当前图基准主干使用固定边权、发送端归一化和质量守恒输运。边权从输入图计算一次，更新块跨节点和传播步共享。对照包括同骨架的接收端归一化、PyG GINE，以及早期每步重算边权的动态扩散。

## 当前结果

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

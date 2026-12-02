# Local Diffusion Routing

局部扩散路由是一组研究动态路由、连续状态传播与稀疏执行的神经网络实验。网格原型在局部邻域选择活跃格子。连续版本在相邻节点间按状态分配传输权重，共享各位置和各轮的状态更新。联合版本增加按活动节点和邻边跳算的执行方式。

| 实验 | 入口或说明 |
|---|---|
| 8×8 网格选择性路由 | [train_digits.py](train_digits.py) |
| 共享权重连续扩散 | [机制与数据](shared_continuous_diffusion/01_mechanism_and_data.md) |
| 连续扩散与稀疏执行 | [联合版本实验汇总](joint_continuous_sparse/当前联合版本_实验汇总.md) |
| DD 稀疏图 | [完整报告](real_sparse_bench/DD真实稀疏图与外部基线_完整实验报告.md) |
| LRGB Peptides | [完整报告](lrgb_peptides/LRGB_Peptides_完整实验报告.md) |
| 其他实验记录 | [协作日志](协作日志.md) |

## 快速运行

在仓库根目录用 Python 3.10 或更新版本安装依赖。DD 和 LRGB Peptides 的 PyG 基线需要额外安装 `torch-geometric`。

~~~bash
python -m pip install torch numpy scipy scikit-learn
python train_digits.py --epochs 1 --output /tmp/ldr-digits.csv
PYTHONPATH=shared_continuous_diffusion python joint_continuous_sparse/run_joint.py audit --output /tmp/ldr-audit
~~~

正式训练的数据位置、划分和命令见各实验报告。Git 仓库收录源码、报告及 JSON/CSV 结果。项目 ZIP 同时包含目录中已有的数据、检查点和训练日志。

# LRGB Peptides 官方划分与无消息传递基线

2026 年 12 月 2 日

本轮接入 Peptides-func 和 Peptides-struct 的官方数据，核对划分，并完成两种无消息传递基线。动态扩散、固定边权扩散及标准 GNN 在该基准上的同协议成绩尚未产生。

## 数据与指标

两个任务分别使用 10 个二元标签的宏平均 AP 和 11 个结构目标的 MAE。官方统计显示平均最短路径为 20.89 跳，平均直径为 56.99 跳。图直径描述通信范围，一个标签需要使用多远的信息仍依任务和模型而定。 [NeurIPS 原论文](https://proceedings.neurips.cc/paper_files/paper/2022/hash/8c3c666820ea055a77726d66fc7d447f-Abstract.html) · [分类数据卡](https://huggingface.co/datasets/LRGB/peptides-functional) · [回归数据卡](https://huggingface.co/datasets/LRGB/peptides-structural)

两个任务的所有划分中，节点特征、边表和键特征的图指纹逐项一致。对应样本按不同标签定义评估。

| 官方划分 | 图数 | 平均节点数 | 最大节点数 | 平均有向边数 |
|---|---:|---:|---:|---:|
| 训练 | 10,873 | 151.54 | 444 | 308.54 |
| 验证 | 2,331 | 149.48 | 435 | 304.27 |
| 测试 | 2,331 | 149.61 | 439 | 304.57 |

测试集有 36 种完整有序图张量指纹与训练集重合、8 种与验证集重合。官方测试表保留全部 2,331 张图，另附排除跨集合精确图张量匹配后的 2,287 图子集。核对依据是节点、键和边表张量，同构或三维构象相同与否需要另行检查。

## 已跑完的基线

第一种基线只使用原子类型频率。第二种使用九列原子类别、三列键类别的边际频率，以及节点和边的对数计数，共 71 维。两种输入均不使用邻接聚合或路径统计。拟合使用训练集，正则强度以官方验证集上的 AP 或 MAE 选择，随后一次评估官方测试集。表中的参数量包括截距。

| 任务 | 输入 | 参数 | 验证 | 官方测试 | 排除精确匹配后的测试 |
|---|---|---:|---:|---:|---:|
| Peptides-func，AP ↑ | 原子类型频率 | 190 | 0.25237 | 0.24430 | 0.24232 |
| Peptides-func，AP ↑ | 原子和键直方图及规模 | 720 | 0.40980 | 0.40268 | 0.40165 |
| Peptides-struct，MAE ↓ | 原子类型频率 | 209 | 0.64041 | 0.66444 | 0.66365 |
| Peptides-struct，MAE ↓ | 原子和键直方图及规模 | 792 | 0.37683 | 0.38866 | 0.38651 |

初次拟合的 NumPy 矩阵乘法产生了运行时警告。最终表使用同一输入、正则网格和指标，以 PyTorch 双精度重新拟合线性读出，检查损失和预测有限。最终数据来自 run_02。

## 外部参照与论文证据

LRGB 复评论文的调参 GCN 在 Peptides-func 上报告 AP 0.6860，在 Peptides-struct 上报告 MAE 0.2460。GINE 的对应结果是 0.6621 和 0.2473，GatedGCN 为 0.6765 和 0.2477。这是文献参照，训练规模和设置来自该论文。此处完成的直方图明显低于这些结果。 [LRGB 复评，表 6](https://openreview.net/pdf?id=rIUjwxc5lj#page=9)

Peptides 两任务适合作为论文主实验的准确率基准。正式比较应使用同一官方划分、原子和键输入，并给动态扩散、固定边权对照和外部 GNN 一致的调参预算。要把准确率提升归因到长程路由，还需要检查相同权重冻结边以及按图直径或传播步数分组的效果。Peptides 最大 444 个节点，512+ 节点的执行规模可继续用 DD 补充，计时和任务成绩分别解释。

## 复现

~~~bash
python histogram_baselines.py --data data --output reproduction
~~~

[代码](histogram_baselines.py) · [划分核对](run_02/official_split_audit.json) · [分类原始结果](run_02/peptidesfunc_histograms.json) · [回归原始结果](run_02/peptidesstruct_histograms.json) · [PyG 数据入口](https://pytorch-geometric.readthedocs.io/en/2.6.0/_modules/torch_geometric/datasets/lrgb.html)

# 补充实验完整结果索引

三组补充实验均已完成：32 次新增正式训练、3 次验证集学习率筛选，以及全部 32 次新增正式测试。14 个不同的旧正式运行经核验后复用。最终状态见 [campaign_status.json](campaign_status.json)。

| 实验 | 结果与说明 | 完整表格 |
|---|---|---|
| 1：分类质量融合 × 池化，3 种子 | [mass_func/README.md](mass_func/README.md) | [REPORT.md](mass_func/REPORT.md) |
| 1：回归质量融合 × 池化，3 种子 | [mass_struct/README.md](mass_struct/README.md) | [REPORT.md](mass_struct/REPORT.md) |
| 2：同宽共享 GINE 分类对照，5 种子 | [shared_gine_func/README.md](shared_gine_func/README.md) | [REPORT.md](shared_gine_func/REPORT.md) |
| 3：回归 Dropout × 学习率，3 种子 | [sensitivity_struct/README.md](sensitivity_struct/README.md) | [REPORT.md](sensitivity_struct/REPORT.md) |

结果对论文结论的含义：

- 分类质量消融中，完整组合均值最高；真实质量融合下的质量池化收益较明确，中间融合独立收益和交互仍有不确定性。
- 回归质量消融中，四组均值接近，预定配对区间均跨零，未观察到分类中的同样收益。
- 同宽共享 GINE 的 AP 为 0.66331，sender_rwse 为 0.66522，差值的配对区间跨零。当前没有明确优于这一更匹配对照的证据。
- RWSE 回归对学习率明显敏感：无 Dropout 时，降低 LR 后 MAE 从 0.25246 改善至 0.24463；Dropout 本身收益未定。这是事后敏感性结果，须保留原主结果和完整四格对照。

这些结果支持讨论具体架构设计的作用、性能的配置依赖与适用范围；不支持无条件宣称传播算子普遍优于 GINE，或质量机制在两个任务上均产生明确收益。所有区间均基于固定数据划分的种子变化，未做多重比较校正。

每个结果目录均提供逐种子原始记录、训练历史、测试锁定和校验值。检查点与逐图预测张量保留在服务器，未纳入 Git。

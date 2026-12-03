"""Render only a completed, sealed experiment matrix into a reviewable report."""
import argparse
import json
from pathlib import Path

from .runner import digest, sha256, verify_complete


def write_report(root):
    summary = json.loads((root / "summary.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    seal = json.loads((root / "test_seal.json").read_text())
    if summary["status"] != "complete" or summary["protocol_sha256"] != digest(protocol):
        raise RuntimeError("No completed matching matrix")
    for name, expected in seal["runs"].items():
        path = Path(name)
        if sha256(path / "complete.json") != expected:
            raise RuntimeError("Run lock changed")
        verify_complete(path, json.loads((path / "job.json").read_text()))
        result = json.loads((path / "test.json").read_text())
        local_seal = Path(seal.get("per_run_seal", {}).get(name, root / "test_seal.json"))
        local_lock = json.loads(local_seal.read_text())
        if local_lock["runs"].get(name) != expected or local_lock["protocol_sha256"] != digest(protocol):
            raise RuntimeError("Group seal membership changed")
        if (result["seal_sha256"] != sha256(local_seal)
                or result["predictions_sha256"] != sha256(path / "predictions.pt")):
            raise RuntimeError("Test artifact changed")
    lines = ["# 约 50 万参数 Peptides：五种子实验结果", "",
             "本报告仅汇总已完成训练、锁定检查点并评估测试集的结果。每行包含种子 0–4；± 为样本标准差。", "",
             "| 任务 / 模型 | 参数 | 官方测试 mean ± SD | 均值 t95 区间 |", "|---|---:|---:|---:|"]
    for key, group in summary["results"].items():
        lo, hi = group["t95_mean_interval"]
        lines.append(f"| {key} | {group['runs'][0]['parameters']:,} | {group['mean']:.5f} ± {group['sample_std']:.5f} | [{lo:.5f}, {hi:.5f}] |")
    lines += ["", "func 指标为 AP（越高越好），struct 为 MAE（越低越好）。", "",
              "## 配对差值", "", "以下差值统一为正数表示 sender_rwse 更好。", "",
              "| 对照 | 配对均值 | 配对 t95 区间 |", "|---|---:|---:|"]
    for key, group in summary["paired"].items():
        lo, hi = group["t95_interval"]
        lines.append(f"| {key} | {group['mean']:.5f} | [{lo:.5f}, {hi:.5f}] |")
    lines += ["", "区间仅反映固定划分上的训练随机性，未校正多重比较；不据此自动宣布统计显著或 SOTA。", "",
              "## 逐种子与资源记录", "",
              "| 模型 | seed | 测试 | 去精确重复测试 | 最佳 epoch | 选定 LR | 训练小时 | 峰值 MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, group in summary["results"].items():
        for run in group["runs"]:
            memory = run["peak_memory_bytes"]
            memory_text = f"{memory/2**20:.1f}" if memory is not None else "N/A"
            lines.append(f"| {key} | {run['seed']} | {run['test']:.5f} | {run['test_without_exact_seen']:.5f} | {run['best_epoch']} | {run['lr']:g} | {run['seconds']/3600:.2f} | {memory_text} |")
    lines += ["", "## 协议与适用范围", "",
              f"每个模型/任务使用调参种子 42，从三种学习率各训练 {protocol.get('tuning_epochs', protocol['epochs'])} 轮后选择，随后五个正式种子各从头训练 {protocol['epochs']} 轮。所有学习率选择先锁定，测试前锁定对应检查点；调参细节见 selection.json，完整配置见 protocol.json。", "",
              "这是统一读出与预算下的外部算子复现。GPS 为 PyG GINE+RWSE 变体，不等同于原论文 GraphGPS+LapPE 配置；GatedGCN 为本项目按原论文公式实现。", "",
              "外部基线与 sender_rwse 都使用 RWSE；sender/receiver 无 RWSE。读出头布局共同匹配，扩散质量池化与外部均值池化有区别。struct 共同采用 N/150 缩放。", "",
              "硬件为共享 GPU，训练耗时不能视为独占硬件的严格算法速度排名。此前 2.4 万参数结果只跑过一个 Peptides 种子，且验证过滤口径不同，不能直接把新旧差值全部解释为扩容收益。", "",
              "全部检查点、原始验证曲线、逐图测试预测、源码/数据摘要均在本运行目录。"]
    (root / "REPORT.md").write_text("\n".join(lines)+"\n")
    print(root / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    write_report(parser.parse_args().root)

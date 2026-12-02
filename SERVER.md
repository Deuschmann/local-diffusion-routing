# 在服务器复现实验

## 1. 准备代码和依赖

有配套 ZIP 时，在空目录解压后进入 `local-diffusion-routing/`。ZIP 包含与 GitHub 版本一致的源码和报告，以及下节的本地数据与已有训练权重。直接克隆公开仓库也可获得代码与结果。

```bash
git clone https://github.com/Deuschmann/local-diffusion-routing.git
cd local-diffusion-routing
```

训练使用 Python 3.10 或 3.11、PyTorch 2.11.0、PyG 2.7.0。Linux CPU 环境可以这样安装。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-server.txt
```

GPU 环境根据服务器驱动安装相应的 CUDA 版 PyTorch 2.11.0，再安装 `requirements-server.txt`。用 `python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'` 检查。 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/)

## 2. 数据布局

| 数据 | 位置 | 公开仓库的准备方式 |
|---|---|---|
| ZINC-12k | `cross_graph_01/data/ZINC/subset/processed/` | 第一次运行时由 PyG 的 ZINC loader 下载和预处理。ZIP 内为已经处理好的官方子集，可直接运行 |
| TU D&D | `real_sparse_bench/data/DD.zip` | 下载项目使用的清洗版，保留仓库中的 `real_sparse_bench/dd_v2/01_split.json` |
| LRGB Peptides | `lrgb_peptides/data/packed_official/` | 下载两个官方 ZIP 到 `lrgb_peptides/data/`，程序首次运行会打包缓存。配套 ZIP 提供两份原始归档和打包缓存 |

下面命令用于只有 GitHub 源码时补齐 D&D 与 Peptides。

```bash
mkdir -p real_sparse_bench/data lrgb_peptides/data
curl -fL https://raw.githubusercontent.com/nd7141/graph_datasets/master/datasets/DD.zip \
  -o real_sparse_bench/data/DD.zip
curl -fL 'https://www.dropbox.com/s/ycsq37q8sxs1ou8/peptidesfunc.zip?dl=1' \
  -o lrgb_peptides/data/peptidesfunc.zip
curl -fL 'https://www.dropbox.com/s/zgv4z8fcpmknhs8/peptidesstruct.zip?dl=1' \
  -o lrgb_peptides/data/peptidesstruct.zip
```

## 3. 跑正式矩阵

ZINC 与 D&D 默认各训练 9 组，80 轮、48 维、8 步，种子 0/1/2。三个模型均完成验证选模并锁定后，脚本才运行该数据集的测试。

```bash
python cross_graph_01/run_matrix.py zinc --device cuda --workers 1
python cross_graph_01/run_matrix.py dd --device cuda --workers 1
```

用 CPU 时切换到 `--device cpu`。CPU 默认并行 3 个种子，单 GPU 默认 1 个进程。日志在 `runs_local/cross_graph/logs/`，测试汇总在 `runs_local/cross_graph/{zinc,dd}/test.json`。相同配置和输出目录可继续中断的训练。更改设备、轮数等运行参数时另设 `--output`。

Peptides 的新入口复用已有 48 维固定扩散和 GINE 模型。回归使用相同的按节点数缩放读出，两个模型的训练预算匹配。每次选择一个任务和种子，完成这对模型的训练和测试。

```bash
python lrgb_peptides/run_matched_width.py run --task func --device cuda
python lrgb_peptides/run_matched_width.py run --task struct --device cuda
```

默认配置是 48 维、8 步、80 轮、种子 0。测试写入 `runs_local/peptides/<task>/seed_<seed>/summary.json`。可传 `--seed 1` 或 `--seed 2` 追加种子。换宽度、步数或预算时使用新的 `--output`。

## 4. 快速检查与历史结果

CPU 端一轮集成检查可用下面的独立输出目录。

```bash
python cross_graph_01/run_matrix.py zinc --epochs 1 --output runs_local/check
python lrgb_peptides/run_matched_width.py smoke --task struct --device cpu
```

正式历史结果中的源文件摘要对应提交 `d56acc4`。旧实验锁和优化器状态保留原运行的源码与环境校验。配套 ZIP 中的历史权重可用于加载模型，服务器从独立运行目录开始新的训练。可复现实验协议记录验证指标、优化步数、最佳检查点及数据摘要。不同设备的浮点运算可能带来分数变化。

# VCGNN：空位中心晶体图神经网络

本仓库公开 VCGNN 及 CGCNN、CAGNN 对照模型的研究代码。
当前为代码发布版，不附带原始数据、预处理图、数据划分文件或模型权重；
运行完整训练前需要自行准备这些文件。下文指标为已有本地实验记录，
不代表当前仓库已提供完整的一键复现材料。

现有 `requirements.txt` 为历史依赖配置；`requirements-observed.txt` 记录
发布整理时本地环境的主要依赖版本，不是经过全新环境安装验证的锁文件。
本地 Python 3.12.13 环境已通过依赖检查和 VCGNN 合成图前向计算检查。

已有 MIT 许可证及原作者版权声明保留在 `LICENSE` 中。

本目录只维护三个正式基线：CGCNN、CAGNN 和 VCGNN。三者使用相同的图数据、
seed-42 随机 90/10 划分和 32 维 Gaussian RBF 键长编码。

## 目录

```text
model/
├── data_loader.py       # 三个模型共用的数据读取
├── train_cgcnn.py       # CGCNN 正式基线
├── train_cagnn.py       # CAGNN 正式基线与共用训练函数
└── train_vcgnn.py       # VCGNN 正式基线

results/
├── cgcnn/baseline_rbf32_seed42/
├── cagnn/baseline_rbf32_seed42/
└── vcgnn/baseline_rbf32_target_global_3layers_seed42/
```

每个结果目录只保留：

- `best_modeldict.pth`：严格验证 MAE 最佳权重；
- `summary.csv`：结构、参数量与 MAE/RMSE/R²。

## 统一设置

- 节点特征：32 维；
- 原始边特征：`[distance, target-edge flag]`；
- 模型边输入：`[32 Gaussian RBF distance channels, target-edge flag]`，共 33 维；
- RBF 范围：0--6 Å，带余弦包络；
- 数据划分：`data/splits/random_holdout90_10_seed42/`；
- 训练图：13,394；验证图：1,544；
- batch size：256；优化器：Adam；损失：L1；
- 最佳模型选择：完整验证集样本加权 MAE。

## 三个模型

| 模型 | 正式结构 |
|---|---|
| CGCNN | `Linear(32,64) -> 2×CGConv(64) -> global mean -> Linear` |
| CAGNN | `NNConv(32,64) -> BatchNorm -> GATConv -> BatchNorm -> global mean -> Linear` |
| VCGNN | `node/edge encoder -> 3×ResidualEdgeBlock -> target + global readout -> MLP` |

## 训练命令

```bash
cd /root/GNN_Defect_Reproduction/04_CAGNN_Reproduction
export PYTHON_BIN=/root/miniconda3/envs/cagnn_env/bin/python

$PYTHON_BIN model/train_cgcnn.py
$PYTHON_BIN model/train_cagnn.py
$PYTHON_BIN model/train_vcgnn.py
```

## 当前最佳 checkpoint

| 模型 | 参数量 | 最佳 epoch | MAE (eV) | RMSE (eV) | R² |
|---|---:|---:|---:|---:|---:|
| CGCNN | 43,649 | 189 | 0.646919 | 0.982313 | 0.611755 |
| CAGNN | 4,272,705 | 73 | 0.391743 | 0.599477 | 0.855406 |
| **VCGNN** | **207,361** | **196** | **0.248827** | **0.356880** | **0.948755** |

CAGNN 在确认 RBF32 已明显改善后按要求提前停止，表中为停止前保存的最佳 checkpoint。
CGCNN 的 RBF32 版本已训练满 200 epochs；在当前结构上，RBF32 没有改善旧标量距离版本，
但为保持三基线统一距离表示，正式代码和保留结果均使用 RBF32。

更详细的冻结配置见 [BENCHMARK.md](BENCHMARK.md)。

## 数据与建图

图由 `graph/build_graphs.py` 生成，邻接使用 `IsayevNN`。重新建图前请注意
`--overwrite` 会覆盖已有约 1 GB JSON 图；常规训练不需要重新建图。

```bash
$PYTHON_BIN validate_data.py
$PYTHON_BIN graph/build_graphs.py --start 0 --stop 10 --workers 2
```

## Dataset3

第三个数据集的 CSV 只有 `v1/v2/...`，而 pristine CIF 没有同名原子标签。
`graph/prepare_dataset3.py` 使用对称等价氧分组和论文发布的三个局域描述符进行匹配，
不会直接按 CIF 氧原子顺序套用编号。当前纳入 2191 条描述符吻合标签，展开为
7973 个目标氧图；其中 447 条（2586 个图）具有严格唯一的位点匹配。

```bash
$PYTHON_BIN graph/prepare_dataset3.py --build-graphs
$PYTHON_BIN validate_dataset3.py

# dataset3（包含描述符吻合但非唯一的记录）
$PYTHON_BIN model/train_cgcnn.py --dataset data3

# dataset1 + dataset2 + dataset3
$PYTHON_BIN model/train_cgcnn.py --dataset data123

# 仅严格唯一映射
$PYTHON_BIN model/train_cgcnn.py --dataset data3_strict
$PYTHON_BIN model/train_cgcnn.py --dataset data123_strict
```

完整的置信度含义、排除原因和文件清单见
[`data/dataset3/README.md`](data/dataset3/README.md)。

### VCGNN 整体数据训练结果

使用 `--dataset data123 --epochs 200 --batch-size 256 --seed 42` 完成训练。
训练集为 20,589 个展开图，验证集为 2,322 个展开图；最佳 checkpoint 位于
epoch 197，验证指标为 MAE 0.250183 eV、RMSE 0.366102 eV、R² 0.951947。

结果目录：
`results/vcgnn/baseline_rbf32_target_global_3layers_seed42_data123/`。

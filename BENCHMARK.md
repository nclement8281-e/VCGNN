# 冻结的三模型基准

## 共同协议

- 数据：`data12`，空位标签级 seed-42 随机 90/10 划分；
- 训练/验证：13,394 / 1,544 个图；
- 节点维度：32；边输入维度：33；
- 边输入：32 个 0--6 Å Gaussian RBF + 1 个目标氧关联边标志；
- batch size 256，Adam(`lr=0.001`, `weight_decay=0.0001`)，L1 loss；
- 每轮在完整验证集计算样本加权 MAE，并保存最佳checkpoint。

## 冻结模型与结果

| 模型 | 结构摘要 | 参数量 | 最佳轮次 | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|---:|
| CGCNN | Linear64 + 2 CGConv + global mean | 43,649 | 189 | 0.646919 | 0.982313 | 0.611755 |
| CAGNN | NNConv + GATConv + global mean | 4,272,705 | 73 | 0.391743 | 0.599477 | 0.855406 |
| VCGNN | 3 ResidualEdge + target/global | 207,361 | 196 | **0.248827** | **0.356880** | **0.948755** |

## 正式文件

### CGCNN

- 代码：`model/train_cgcnn.py`
- 权重：`results/cgcnn/baseline_rbf32_seed42/best_modeldict.pth`
- 指标：`results/cgcnn/baseline_rbf32_seed42/summary.csv`

### CAGNN

- 代码：`model/train_cagnn.py`
- 权重：`results/cagnn/baseline_rbf32_seed42/best_modeldict.pth`
- 指标：`results/cagnn/baseline_rbf32_seed42/summary.csv`

### VCGNN

- 代码：`model/train_vcgnn.py`
- 权重：`results/vcgnn/baseline_rbf32_target_global_3layers_seed42/best_modeldict.pth`
- 指标：`results/vcgnn/baseline_rbf32_target_global_3layers_seed42/summary.csv`

这些数值来自同一个验证集，该验证集同时参与最佳checkpoint选择，不应当被描述为独立测试集结果。

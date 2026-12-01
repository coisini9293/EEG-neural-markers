# FACED 频带功率共波动状态分析

## 分析对象

公开 DE 文件的单被试形状为：

```text
(视频, 通道, 秒, 频带) = (28, 32, 30, 5)
```

本模块使用前 30 个头皮通道和 θ、α、β 三个频带，在每个视频内部使用 15 秒滑窗估计
Ledoit–Wolf 收缩相关矩阵，再聚类得到离散状态。

严格来说，这些状态是**频带功率共波动状态**，不是相位同步、相干、源空间连接或因果网络。
每秒 DE 已丢失原始波形和相位，不能从中恢复这些信息。

## 防止数据泄漏

- 被试随机拆分为发现集和独立验证集；
- 标准化、PCA、状态数选择和 KMeans 只在发现集拟合；
- 验证集只映射到固定状态并执行统计检验；
- 窗口不跨视频边界；
- 统计单位是被试，不是重叠滑窗。

## 运行

在 `faced/` 目录执行：

```bash
python -m dynamic_network.run_analysis
```

常用参数：

```bash
python -m dynamic_network.run_analysis \
  --window-seconds 15 \
  --stride-seconds 1 \
  --fit-stride-seconds 3 \
  --k-min 2 \
  --k-max 6 \
  --seed 7
```

快速调试：

```bash
python -m dynamic_network.run_analysis --max-subjects 12 --k-max 3
```

## 输出

每次运行在 `faced/results_dynamic_network/de_states_时间戳/` 生成：

- `run_config.json`：完整参数和方法边界；
- `subject_split.csv`：发现集与验证集；
- `k_selection.csv`：状态数选择；
- `state_model.joblib`：发现集拟合的固定模型；
- `state_centroids.npz`：各状态、各频带的相关矩阵；
- `window_states.csv`：每个试次内窗口的状态；
- `trial_metrics.csv`：视频级状态占比、切换率、熵和驻留代理；
- `subject_condition_metrics.csv`：正性、负性和中性条件汇总；
- `subject_emotion_metrics.csv`：九类情绪汇总；
- `transition_matrices.npz`：视频内状态转移计数；
- `statistical_results.json`：独立验证集的被试级置换检验；
- `report.md`：结果解释；
- `figures/`：状态数、质心矩阵、正负条件和九情绪图。

## 结果解释

状态编号按平均共波动强度从低到高排序，不代表安抚等级。正性与负性视频的比较只说明
FACED 情绪视频中的状态组成差异，不能直接证明音乐具有安抚作用。

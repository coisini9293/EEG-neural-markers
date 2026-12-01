# FACED 多模型训练（CNN / LSTM / RNN / SVM）

用 `EEG_Features/DE` 或 `PSD` 的被试级特征，训练四种模型，**深度模型优先走 Apple MPS**，结果写入独立目录 `faced/results_models/`。

## 数据约定

| 项       | 说明                                             |
| -------- | ------------------------------------------------ |
| 特征形状 | `(视频, 通道, 秒, 频段)` = `(28, 32, 30, 5)` |
| 样本粒度 | 每一秒一个样本 → 特征`(32, 5)`                |
| `cls2` | 去掉中性视频 12–15，正负各 12 段                |
| `cls9` | 九类情绪，28 段视频                              |
| 划分     | 被试间 K 折（默认 5 折，用第 0 折验证）          |

## 快速运行

在项目 `faced` 目录下：

```bash
# 全量（123 被试；默认 epochs=100，patience=15 早停）
python train_models/run_all.py --feature de --label-type cls2

# 调试：少被试
python train_models/run_all.py --max-subjects 10 --epochs 50 --patience 10 --models cnn lstm rnn svm

# 九分类 + PSD
python train_models/run_all.py --feature psd --label-type cls9 --max-subjects 20

# 强制 CPU
python train_models/run_all.py --no-mps --max-subjects 5 --epochs 30 --patience 8
```

深度模型在验证准确率连续 `--patience` 轮不提升时自动早停，并回载最优权重。

## 复现论文 DE+SVM 结论

论文复现入口只训练 SVM，不运行 CNN、LSTM、RNN：

```bash
python train_models/run_paper_svm.py --label-type cls2
```

该入口使用全部 123 位被试并执行：

1. 取官方 SVM 使用的前 30 个通道、5 个 DE 频段；
2. 根据 `After_remarks.mat` 恢复每位被试的实际视频播放顺序；
3. 每折仅用训练被试估计先验均值/方差，执行 decay=0.990 的 running normalization；
4. 使用官方参数做 LDS/Kalman 平滑；
5. 被试内特征标准化；
6. 10 折跨被试 LinearSVC，随机种子 7，搜索官方 C 网格。

结果保存到：

```text
faced/results_models/paper_svm_cls2_{时间戳}/
  run_config.json
  summary.json
  subject_scores.csv
  folds/
    fold_00.json
    fold_00.joblib
    ...
```

论文二分类跨被试目标为 `69.3% ± 1.5%`。SVM 使用 scikit-learn，仅运行在 CPU；
Apple MPS 只适用于 PyTorch 深度模型。

本机首次完整复现结果：

```text
DE + LinearSVC，123 人，10 折跨被试
复现：71.41% ± 1.41%
论文：69.30% ± 1.50%
逐被试准确率与官方结果相关：r = 0.850
```

结果位于 `results_models/paper_svm_cls2_20260719_175804/`。复现值略高于论文，
主要因为公开 `EEG_Features/DE` 是 32 通道、5 频段版本，而官方 SVM 中间代码存在
`30×4` 与 `30×5` 的版本不一致；本实现遵循 `save_de.py` 和论文描述，使用前 30 通道、
完整 5 频段，并使用当前 scikit-learn 求解器。

## 结果目录

每次运行生成：

```
faced/results_models/{feature}_{label}_{时间戳}/
  run_config.json
  summary.json
  cnn/   cnn_best.pt  cnn_metrics.json
  lstm/  lstm_best.pt lstm_metrics.json
  rnn/   rnn_best.pt  rnn_metrics.json
  svm/   svm_best.joblib svm_metrics.json
```

## 模型说明

- **CNN**：`(1, 通道, 频段)` 二维卷积
- **LSTM / RNN**：通道为序列长度、频段为特征维
- **SVM**：`LinearSVC`，特征展平为 `32×5`，在 CPU 上网格搜 C

## 依赖

`torch`（MPS）、`numpy`、`scikit-learn`、`joblib`

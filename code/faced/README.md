# FACED 说明

## 内容

| 目录 | 用途 |
|------|------|
| `EEG_Features/` | 123 人 DE / PSD |
| `Code/` | 官方预处理与验证 |
| `train_models/` | CNN/LSTM/RNN/SVM；论文 SVM 复现 |
| `neuro_markers/` | β/α、θ/α、α 神经标志验证 |
| `dynamic_network/` | DE 频带功率共波动状态 |
| `results_models/` | 分类结果 |
| `results_neuro_markers/` | 标志验证结果 |
| `results_dynamic_network/` | 状态模型、统计、表格和图 |

## 运行

```bash
cd faced

# 论文 SVM 复现
python train_models/run_paper_svm.py --label-type cls2

# 多模型（可只跑 svm）
python train_models/run_all.py --models svm --feature de --label-type cls2

# 主分析：九类情绪 × β/α、θ/α、α_log（推荐 DE，30 通道）
python neuro_markers/run_emotion_analysis.py --feature de
# 结果在 results_neuro_markers/emotion9_de_<时间戳>/ 与 report.md

# 旧四梯度代理验证（兼容保留，不再作为主结论）
python neuro_markers/run_validation.py --feature de

# 发现集拟合状态、独立验证集统计
python -m dynamic_network.run_analysis
# 结果在 results_dynamic_network/
```

动态状态使用每秒 DE 的 15 秒滑窗 Ledoit–Wolf 共波动矩阵，不能解释为相位同步或因果连接。
详细方法见 `dynamic_network/README.md`。

# 自采 EEG 网络状态分析

面向 `data/eeg_filtered_*.csv` 的探索性 **频带功率共波动状态** 分析。

## 含义边界

- 是 θ/α/β 功率共波动状态，不是相位同步、源空间连接或因果网络。
- n=4 只支持试点与方向描述，不宣称总体安抚疗效。
- 音乐顺序固定，不做“哪种风格最好”的因果排序。

## 运行

```bash
PYTHONPATH=. python -m self_network_states.run_analysis
PYTHONPATH=. pytest -q tests/self_network_states -m unit
```

## 输出

`results_self_network_states/self_states_<时间戳>/`

- `report.md` / `report.docx`
- `main_common13/`：主分析
- `sensitivity_full16_noS01/`：排除 S01 后的敏感性分析
- `figures/`：汇总图

最新报告也会同步到 `docs/数据分析报告/网络状态分析/自采网络状态分析报告.md`。

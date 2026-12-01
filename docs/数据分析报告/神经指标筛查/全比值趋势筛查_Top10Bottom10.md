# 全比值趋势筛查（自采1三份 + 自采2 Top10/Bottom10）

## 方法

- 频带：`{'delta': (1.0, 4.0), 'theta': (4.0, 8.0), 'alpha': (8.0, 14.0), 'beta': (14.0, 30.0), 'gamma': (30.0, 47.0)}`
- 特征数：30（含功率、log、双向比值）
- 自采1：Useful Results 三份，n=12
- 自采2：有效且可重算条件 n=49；Top10 E=37.03–55.10；Bottom10 E=0.00–21.43
- **有趋势候选**：Top10 清晰（偏好≥70% 或 p<0.05）且自采1均值方向与 Top10 相同
- **强候选**：上述成立，且 Top10 与 Bottom10 的均值 Δ 方向相反（高低分化）
- 互逆比值（如 α/β 与 β/α）报告时去重，只保留一条

## 结论先行

去重后共 **18** 个有趋势候选（其中强候选 10 个）。

### 优先看比值（更抗整体幅度漂移）

**强比值（Top10清晰 + 自采1同向 + 高低均值相反）**：
- `beta_over_delta` → Top10 **down** （90%，p=0.0107）
- `gamma_over_delta` → Top10 **down** （90%，p=0.0107）
- `beta_over_alpha` → Top10 **down** （70%，p=0.172）

**其他同向比值候选（高低未分化）**：
- `delta_over_alpha` → up （Top10 90%）
- `theta_over_alpha` → up （Top10 90%）
- `theta_over_beta` → up （Top10 90%）
- `theta_over_gamma` → up （Top10 90%）
- `delta_over_theta` → up （Top10 80%）

### 完整候选表（含功率/log，去重）

| 特征 | Top10方向 | Top10比例 | Top10 p | 自采1方向 | 高低均值相反 |
|---|---|---:|---:|---|---|
| `power_theta` | up | 1.00 | 0.000977 | up | 是 |
| `power_alpha` | up | 1.00 | 0.000977 | up | 是 |
| `power_beta` | up | 1.00 | 0.000977 | up | 是 |
| `power_gamma` | up | 1.00 | 0.000977 | up | 是 |
| `log_gamma` | up | 1.00 | 0.000977 | up | 是 |
| `power_delta` | up | 0.90 | 0.0107 | up | 是 |
| `log_delta` | up | 0.90 | 0.0107 | up | 是 |
| `beta_over_delta` | down | 0.90 | 0.0107 | down | 是 |
| `gamma_over_delta` | down | 0.90 | 0.0107 | down | 是 |
| `beta_over_alpha` | down | 0.70 | 0.172 | down | 是 |
| `log_theta` | up | 1.00 | 0.000977 | up | 否 |
| `log_alpha` | up | 1.00 | 0.000977 | up | 否 |
| `log_beta` | up | 1.00 | 0.000977 | up | 否 |
| `delta_over_alpha` | up | 0.90 | 0.0107 | up | 否 |
| `theta_over_alpha` | up | 0.90 | 0.0107 | up | 否 |
| `theta_over_beta` | up | 0.90 | 0.0107 | up | 否 |
| `theta_over_gamma` | up | 0.90 | 0.0107 | up | 否 |
| `delta_over_theta` | up | 0.80 | 0.0547 | up | 否 |

## 全部候选明细（含互逆，未去重）

- [强] `power_theta`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值down
- [强] `power_alpha`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值down
- [强] `power_beta`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值down
- [强] `power_gamma`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值down
- [强] `log_gamma`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值down
- [强] `power_delta`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值down
- [强] `log_delta`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值down
- [强] `beta_over_delta`：Top10 down 1↑/9↓ (prop=0.90, p=0.0107)；自采1均值down；Bottom10均值up
- [强] `gamma_over_delta`：Top10 down 1↑/9↓ (prop=0.90, p=0.0107)；自采1均值down；Bottom10均值up
- [强] `beta_over_alpha`：Top10 down 3↑/7↓ (prop=0.70, p=0.172)；自采1均值down；Bottom10均值up
- [候选] `log_theta`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值up
- [候选] `log_alpha`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值up
- [候选] `log_beta`：Top10 up 10↑/0↓ (prop=1.00, p=0.000977)；自采1均值up；Bottom10均值up
- [候选] `delta_over_alpha`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值up
- [候选] `delta_over_beta`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值up
- [候选] `delta_over_gamma`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值up
- [候选] `theta_over_alpha`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值up
- [候选] `theta_over_beta`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值up
- [候选] `theta_over_gamma`：Top10 up 9↑/1↓ (prop=0.90, p=0.0107)；自采1均值up；Bottom10均值up
- [候选] `delta_over_theta`：Top10 up 8↑/2↓ (prop=0.80, p=0.0547)；自采1均值up；Bottom10均值up
- [候选] `alpha_over_beta`：Top10 up 7↑/3↓ (prop=0.70, p=0.172)；自采1均值up；Bottom10均值up

## 仅 Top10 清晰、但自采1不同向（不纳入主候选）

- `alpha_over_delta` Top10 down prop=0.90；自采1=up
- `alpha_over_theta` Top10 down prop=0.90；自采1=up
- `beta_over_theta` Top10 down prop=0.90；自采1=up
- `gamma_over_theta` Top10 down prop=0.90；自采1=up
- `theta_over_delta` Top10 down prop=0.80；自采1=up

## 说明

1. 这是探索性筛查，n(Top10)=10、n(自采1)=12，显著不等于已验证标志。
2. 主结论优先看「强候选」：高低安抚分组均值方向分化，且自采1同向。
3. `A_over_B` 与 `B_over_A` 是同一比值的正反写法，证据只计一次。

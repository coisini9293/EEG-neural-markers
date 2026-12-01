# EEG-neural-markers

基于 EEG 神经标志的音乐风格安抚效应量化研究代码仓库。

## 目录结构

| 路径 | 说明 |
|------|------|
| `code/faced/` | FACED 相关预处理、神经标志、训练与校验 |
| `code/analysis/` | 实验一/补充实验等分析脚本 |
| `code/eeg_lab/` | 浏览器端实验台（Serial EEG + 试听流程） |
| `code/student/` | 学生侧音乐生成与前端 |
| `code/tests/` | 单元测试 |
| `generation_bench/` | **ACE-Step 1.5 本地部署与冒烟测试** |
| `ace_step/scripts/` | **实验 A：ACE-Step 台架编排脚本** |
| `docs/` | 技术规定与方案文档（实验 A/B/C、会议纪要等） |
| `docs/实验报告/` | 阶段性实验报告与附件（含 ACE-Step 台架阶段报告） |
| `zzz/` | 本机旧工程整包归档（仅本地，已 gitignore） |

数据、结果与音频默认不进仓库（见 `.gitignore`）；`docs/` 需要入库。

## ACE-Step 1.5 本地部署（已跑通冒烟）

| 项 | 路径/命令 |
|---|---|
| conda 环境 | `ace_step`（由 `caries` 克隆；`torch 2.14.0+cu130`，勿再 pip 装 torch） |
| 源码 | 建议放在无中文路径，例如 `E:\python_project\ACE-Step-1.5` |
| 权重 | 例如 `E:\models\ace-step\checkpoints`（`acestep-v15-turbo` / `acestep-v15-xl-turbo` + `acestep-5Hz-lm-1.7B`） |
| 环境模板 | [`generation_bench/configs/ace_step_local.env.example`](generation_bench/configs/ace_step_local.env.example) → 复制为 `ace_step_local.env` |
| 冻结草稿 | [`generation_bench/configs/ace_step_freeze_stub.yaml`](generation_bench/configs/ace_step_freeze_stub.yaml) |
| pip 约束 | [`generation_bench/configs/ace_step_pip_constraints.txt`](generation_bench/configs/ace_step_pip_constraints.txt) |
| 权重哈希 | [`generation_bench/configs/checkpoint_hashes.json`](generation_bench/configs/checkpoint_hashes.json) |

```powershell
# 可选：下载/校验权重
powershell -ExecutionPolicy Bypass -File generation_bench/scripts/00_setup_ace_step.ps1

# 启动 API（默认 127.0.0.1:8001）
powershell -ExecutionPolicy Bypass -File generation_bench/scripts/01_start_ace_api.ps1

# 另开终端：冻结参数冒烟（60s 无人声 wav）
E:\conda_envs\ace_step\python.exe generation_bench/scripts/02_smoke_text2music.py
```

冒烟验收（已通过）：时长 `60.0s`、采样率 `48000`、返回 metas 的 bpm/key/拍号与请求一致、`thinking`/`use_cot_*` 均为 false。本地日志与 wav 写在 `generation_bench/outputs/smoke/`（不入库）。

### 实验 A 台架脚本

在 ACE API 已启动的前提下，可用：

```powershell
E:\conda_envs\ace_step\python.exe ace_step/scripts/run_expa.py --help
```

运行产物（`ace_step/raw|accept|reject|paired|logs|measures`）仅保存在本机。

## 快速入口（既有模块）

- EEG Lab：`code/eeg_lab/README.md`
- FACED：`code/faced/README.md`
- 学生音乐生成：`code/student/1-music/README.md`

# 按项目选择程序与安装入口

更新：2026-12-01。请同时核对项目、平台版本、插件版本、科学协议与数据中的运行快照。

| 项目/用途 | 已知版本 | 发布情况 |
|---|---|---|
| main已发布起步准备平台 | 平台1.4.0、起步协议1.2.0 | 以下保留原安装说明；不称为全部项目最新程序 |
| 实验C新曲收益与闭环迭代插件 | 插件0.1.0（`expc_closed_loop_rc12`），随RC12统一平台1.4.0整包（共10插件），协议V1.0草案冻结 | 本地新增，未经硬件测试；见[设计页](../实验设计/06_实验C新曲收益与闭环迭代.md)；27 首合格 WAV 放在 `Python/expc_audio/` |
| 实验B前瞻预测插件 | 插件0.1.0（`expb_forward_prediction_rc12`），随RC12统一平台1.4.0整包，协议V1.1草案冻结 | 本地新增，未经硬件测试；见[设计页](../实验设计/05_实验B前瞻预测.md)；音频文件另行放入 `Python/expb_audio/` |
| 肩部11月19日开发版 | PR40固定提交292cee5 | [开发代码](https://github.com/chengyang0129-bot/eeg-lh001-project/tree/292cee516c199a24f2828bf6caae4b1ecc0f0c65)，未并入main |
| 肩部本地联合采集交付包 | 平台1.12.1、插件2.0.1、科学协议1.3.0 | 已核验本地ZIP；尚未发布本仓库Release；不是最终融合/机械控制包 |
| 肩部后续融合与真人穿戴控制 | 见各实际运行快照 | 最终安装包与源码未在本次全量匹配，不用早期采集包代替 |

[肩部版本与数据归档清单](../analysis_reports/shoulder_motor_intent_closeout_20261129/PROGRAM_AND_DATA.md) · [当前采集基线](../CURRENT_ACQUISITION.md) · [开发与合并状态](../COLLABORATION_STATUS.md)。

## main中已发布起步平台1.4.0的安装说明（2026-11-12）


本节版本：**RC12统一平台1.4.0 · 2026-11-12**。起步协议1.2.0；神经分析/跨日模型仍1.1.0。

**[完整离线包下载](https://github.com/chengyang0129-bot/eeg-lh001-project/releases/tag/rc12-unified-1.4.0-20261112)**：选择 `EEG_RC12_UNIFIED_1.4.0_FULL_20261112.zip`，不是自动Source code ZIP。

1. 解压到新目录，保留旧版本与所有会话。
2. 首次双击 `01_离线安装.bat`；电脑须64位带Tk的Python3.11或3.12。
3. `START_WINDOWS.bat` → 主平台接线确认 → “6 插件” → **起步准备（本项目）v1.4.0**。
4. 采集设置页选侧别、长短版与坐休间隔；地贴在“地贴/设备”页。先教学，再35秒QC、短版和逐轮复核。

默认短版任务2分40秒，长版13分40秒，另加QC35秒及人工等待。短版8轮无中途强制休息；长版每8轮坐休60秒。每轮站稳仍由操作者全屏按空格/回车或蓝色按钮确认。

本项目真实运动意图帽：C3=CH0、C4=CH1、Cz=CH2。共享默认仍广域，须在平台按真实接线选择；不自动换帽。已刷RC12无须重刷，不只替换单个py，不复制旧.venv。

完整包含Arduino、Python、8个插件、23个离线wheel；不含解释器、真人记录或机器设置。

[变更及限制](RC12_GAIT_PREP/RELEASE_NOTES_1.4.0.md) · [现场操作](RC12_GAIT_PREP/00_先看这里_起步准备.txt) · [验证](RC12_GAIT_PREP/validation/UX_1.4.0_VALIDATION.txt) · [16:27试采摘要](../evidence/20261112_1627/README.md) · [实验设计](../实验设计/01_帕金森起步准备.md)。

[旧1.3.0完整包](https://github.com/chengyang0129-bot/eeg-lh001-project/releases/tag/rc12-unified-1.3.0-20261112)保留。新版仅完成软件验证，需先实机短版确认。

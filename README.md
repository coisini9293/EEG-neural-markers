# 基于 EEG 神经标志的音乐风格安抚效应量化研究

新对话先读 [`docs/口径与歧义.md`](docs/口径与歧义.md)。里面是已经澄清过的说法，包括：文中的「跑酷」是玩游戏诱发，不是真正的跑酷。

当前规划：[`docs/补充实验阶段相关/新方案_主观为主_脑电为辅.md`](docs/补充实验阶段相关/新方案_主观为主_脑电为辅.md)（2026-11-29 草案）。网站主观评分约 600 人为主，脑电约 24 人为辅。标题、受试者人群和伦理批准时间还有待定，见该文件第二节。

计算机课题（Stephen，个体化音乐生成与脑电反馈）：设计原文是 `docs/计算机课题_Stephen/Stephen_个体化音乐生成与脑电反馈创新设计.docx`，实验固定稿是 [`docs/计算机课题_Stephen/Stephen_实验方案固定稿_v1.md`](docs/计算机课题_Stephen/Stephen_实验方案固定稿_v1.md)（2026-11-30，逐条溯源原设计；原设计没规定的项目列在固定稿第 12 节，补齐前不开始对应实验）。固定稿里的结构化后端写作 Music ControlNet，但它没有官方代码和权重，目前无法运行，处理办法见固定稿第 0 节。真人实验的生成后端仍是 Suno `V5_5`。

自采脑电的当前数字以 `results/self_eeg_20261125/` 为准（2026-11-25 统一重算）。`zzz/results/` 里的旧表已经作废，不要把 21/27、6/9、旧 Wilcoxon 和旧 W1 抄进新稿。

实验一 SVM 的当前数字以 `results/svm_retrain_20261126/` 为准。留一记录的五分类准确率是 20.7%（平衡准确率 13.9%），低于「始终猜游戏」的 50%。同一划分下线性 SVM、径向基 SVM、逻辑回归、随机森林的准确率是 20.8%、21.5%、23.5%、26.9%，见 `results/svm_model_compare_20261126/`。游戏只留 30 秒、五类数量拉平之后，线性 SVM 四次平均 19.0%。同一设定下径向基 SVM、逻辑回归、随机森林的平均准确率是 16.8%、20.7%、25.1%，随机森林最高，五类随机仍是 20%。见 `results/svm_balanced_game_20261126/model_compare_balanced.json`。原先 91.7% 来自把相邻秒随机拆开、并在测试秒上选 C，不能再引用。`docs/数据分析报告/阶段一/SVM结果分析.md` 里的 91.7% 和正式实验 62% 都是旧模型。

实验三用 9 个人做音乐对静默的留人检验，数字在 `results/svm_exp3_20261126/`。差分熵的准确率是 50%（始终猜音乐是 75%），平衡准确率 51.9%，标签打乱后的 p 约 0.26。不能说明换一个人还能分开。

环境用 conda 的 `py11`。

## 目录

```text
data/                 原始与采集文件。不归档、不覆盖
  stage1/             实验一。论文用 S02、S03、S04
  stage2/             实验二。54 个条件
  S01/ … S09/         实验三。每人只用下面列出的那一次完整记录
  faced/              FACED 公开特征
  makeup/             三个条件补采前的记录，已并入 stage2
  archives/           压缩备份
code/                 代码。根目录的「学生代码」「analysis」等是指向这里的软链接
results/
  self_eeg_20261125/  自采三项实验的当前结果
  faced_screening/    FACED 筛选表（没有重跑）
  full_band_ratio_screen/  只保留 FACED 特征表
  suno_acoustic_audit/     声学测量（没有重跑，测的是响度归一化之前的文件）
materials/            比赛材料和当前论文。docs/材料 指向这里
docs/                 设计说明、论文稿件、分析报告，按内容分文件夹，索引见 docs/README.md
zzz/                  已淘汰的分析结果。说明见 zzz/README.md
```

## 项目规定

受试者都是男性，22–25 岁，自愿参加并知情同意。论文里作者写「姓名待填」，不写伦理批号。

三次实验的诱发都是玩游戏，不是受试者去做跑酷。实验一每轮约 5 分钟，实验三每轮 60 秒。实验一的 3 人和实验三的 9 人不是同一批。实验二是另外 1 名受试者、54 个条件，不是作者本人。

参考电极是右耳耳垂。右腿驱动接右脚内侧脚踝。论文不写字节序。

频段锁定为：δ 1–4、θ 4–8、α 8–14、β 14–30、γ 30–47 Hz。不要再用 α 8–13 Hz、β 13–30 Hz。

预处理：50 Hz 陷波，1–47 Hz 带通，去掉削波、近乎平坦和互相关系数绝对值大于 0.995 的通道，再做 FastICA（最多 15 个成分，随机种子 42）。去掉与 Fz 相关的眼电、符合心跳周期的心电，以及 40 Hz 以上能量超过 70% 的成分，然后平均参考。γ 比值在这套清理之后计算。实验三用墙钟算出的实测采样率；实验一和实验二的文件没有采样时钟，仍用 250 Hz。

推断单位是人。实验三主窗口是刺激开始后 10–40 秒，同时保留 0–30、30–60 和 0–60 秒。

实验一音乐顺序固定：激进流行、轻电子、古典钢琴、正念冥想。比较的是每段音乐最后 30 秒和它前面那段游戏的最后 30 秒。用这三份文件：

| 人 | 文件 |
| --- | --- |
| S02 | `data/stage1/eeg_filtered_20260723_151742.csv` |
| S03 | `data/stage1/eeg_filtered_20260725_100920.csv` |
| S04 | `data/stage1/eeg_filtered_20260725_142309.csv` |

`eeg_filtered_20260720_155723.csv` 不进入这三个人的分析。

实验三只分析下面这 9 次完整记录。S03 的 `l9-S03-20261122-141947-s4dk9`，以及 S07、S09 的 `_fragments`，都不分析。

| 人 | 记录 |
| --- | --- |
| S01 | `l9-S01-20261122-110253-ebh41` |
| S02 | `l9-S02-20261122-135100-80fi4` |
| S03 | `l9-S03-20261122-142044-kgi5a` |
| S04 | `l9-S04-20261122-145125-v66zx` |
| S05 | `l9-S05-20261122-153439-g1q45` |
| S06 | `l9-S06-20261122-160026-ihrfk` |
| S07 | `l9-S07-20261123-111244-opm15` |
| S08 | `l9-S08-20261123-132728-p8fc3` |
| S09 | `l9-S09-20261123-135648-aclo8` |

音乐由 Suno `V5_5` 生成（`code/student/1-music/generate_music.py`）。速度 T1/T2 写成 60/80 BPM；节奏、明亮度、动态的 1/2/3 档写成 20/50/80。播放文件线性归一到 −22.5 dBFS，播放设备音量固定。声学表里的响度是归一化前测的，不能写成「播放响度没有控制」。

**实验二新规则音乐（2026-11-29）**：Suno 对提示词参数的控制不严格，所以新方案按**归一化后的实测值**分档，不按提示词标签。规则和固定切点见 [`docs/补充实验阶段相关/实验二音乐参数档次划分规则.md`](docs/补充实验阶段相关/实验二音乐参数档次划分规则.md)，代码实现在 `code/analysis/exp2_param_rules.py`。目前 54 格只填上 47 格，缺 `T1R2B3D2`、`T1R3B1D3`、`T1R3B2D2`、`T2R1B3D3`、`T2R2B1D3`、`T2R3B2D2`、`T2R3B2D3`。已打包的 47 首在 `data/archives/实验二新规则音乐包_20261129_47首.zip`，不能当完整 54 条件用。补生成的原始曲目和日志在 `data/exp2_v2_music/`，补生成消耗了约 864 点 Suno 额度（1078 → 214）。分析环境用 conda 的 `exp2music`（py11 里没有 librosa）。

## 当前论文

`materials/论文/main.tex`、`main.pdf` 与 `main.docx` 的日期是 2026-11-25。Word 稿用 Word 打开时会刷新目录页码。标题仍是《基于 EEG 神经标志的音乐风格安抚效应量化研究》。自采数字来自 `results/self_eeg_20261125/`。FACED 筛选没有重跑。声学表没有重测，RMS 是归一化前的读数。

配图脚本：`python code/analysis/make_paper_20261125_figs.py`。旧图副本在 `materials/论文/figures/zzz/pre_20261125/`。

## 常用命令

```bash
# 自采三项实验统一重算（结果写入 results/self_eeg_20261125/）
conda run -n py11 python code/analysis/rerun_unified_20261125.py

# 实验一 SVM：留一记录重训（结果写入 results/svm_retrain_20261126/）
conda run -n py11 python code/analysis/retrain_stage1_svm.py

# 实验一：同一留一记录划分下比较四种分类器
conda run -n py11 python code/analysis/exp1_model_compare.py

# 实验三 SVM：音乐对静默，按人留出（结果写入 results/svm_exp3_20261126/）
conda run -n py11 python code/analysis/exp3_svm_music_silence.py

# FACED 筛选图（公开数据，不重跑特征）
conda run -n py11 python code/analysis/make_faced_screening_fig.py

# 实验二新规则：为空格子补生成 Suno 音乐（要联网，消耗额度）
conda run -n exp2music python code/student/1-music/fill_empty_cells.py

# Suno V6 系列控制力小试（3 个 V5_5 填不上的格子 × V6/V6_WILD/V6_MINI，各出 2 首；约消耗 108 点额度）
# 结果在 data/exp2_v2_music/v6_probe/（2026-11-30 已跑：18 首里整格命中 0，D 维命中 2 首，没有明显优于 V5_5）
conda run --no-capture-output -n exp2music python code/student/1-music/v6_control_probe.py --dry-run   # 只看提示词和额度
conda run --no-capture-output -n exp2music python code/student/1-music/v6_control_probe.py --summarize-only  # 不联网，重写汇总

# 实验二新规则：归一化全部曲目、按复测值分档、每格选一首并打包
conda run -n exp2music python code/analysis/build_exp2_54_music.py

# 实验二 Suno 音乐打包：108 首 mp3 + 逐曲清单 + 说明（写入 data/archives/，只用标准库）
python3 code/analysis/pack_exp2_suno_music.py
```

`code/analysis/l9_full_analysis.py` 和 `code/analysis/make_paper_20261124_figs.py` 仍指向已归档的旧结果。重画论文图之前不要用它们生成新的正式数字。


## ʵ��A�׶��Ա���

�� `docs/ʵ�鱨��/`���� ACE-Step ̨�ܱ��桢�˹����й�ѡ���븽������


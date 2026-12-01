这是 FACED 数据集的预处理与技术验证开源代码。

# 预处理与验证代码

## 预处理

**main.py**

预处理流水线主文件，步骤如下：

1. **unit_adjust**：不同被试记录的 EEG 单位可能不同（μV 或 V），全部统一为 μV
2. 截取每段视频的**最后 30 秒**
3. **降采样**：必要时降至 250 Hz
4. **带通滤波**：0.05–47 Hz
5. **坏导联插值**：用 MNE 的 `interpolate_bads()` 插值坏通道
6. **ICA**：按 MNE 惯例做独立成分分析；以 FP1/2 作为眼电代理，用 `ica.find_bads_eog()` 与 `ica.exclude` 自动剔除含眼电伪迹的成分；也可手动剔除
7. **重参考**：转为平均参考（CAR）
8. **data_organized**：两批被试电极空间位置相同，但有 6 个因设备设置名称不同；按 Cohort 2 调整电极顺序（详见 `Electrode_Location.xlsx`）
9. 将每位被试的预处理结果保存为 `.pkl`

每位被试的预处理 EEG 为三维矩阵：`视频数 × 电极数 × (试次时长 × 采样率)`。视频段数为 28，顺序按 `Stimuli_info.xlsx` 中的视频编号重排；电极数为 32，顺序见 `Electrode_Location.xlsx`；每段试次 30 秒，采样率 250 Hz。

预处理相关类与函数见 `Preprocessing.py`。

所需依赖见 `torch_ubuntu.yml` 或 `torch_win.yml`（按操作系统选择）。建议用 Anaconda 建虚拟环境：

```bash
conda env create -f torch.yml
```

随后用 `.pkl` 做验证：（1）相关分析：频谱功率与主观情绪评分平均相关系数的地形图；（2）分类分析：DE + SVM。

本数据集还提供跨被试情绪识别的 **CLISA**（Contrastive Learning for Inter-Subject Alignment）代码：
Shen, X., Liu, X., Hu, X., Zhang, D. & Song, S. Contrastive learning of subject-invariant EEG representations for cross-subject emotion recognition. IEEE Transactions on Affective Computing (2022).
CLISA 论文的预处理略有不同，因此提供 `--clisa_or_not` 选项。

**运行示例：**

```bash
mkdir Processed_data; mkdir Clisa_data
python main.py --clisa-or-not yes
```

## 特征计算

**features_extract.py**

计算常用 EEG 特征：微分熵（DE）与功率谱密度（PSD）。在预处理数据上，按互不重叠的 1 秒窗、5 个频段（δ、θ、α、β、γ）计算。公式遵循 SEED 数据集做法（https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html）。

每位被试的 DE / PSD 为四维矩阵：`视频数 × 电极数 × 试次时长(秒) × 频段数`。

---

# 验证

## 相关分析（Correlation_analysis）

**Behavioral_Data_validation.py**
读取每段视频后的主观情绪评分，用重复测量方差分析（rmANOVA）与事后检验，检验视频范式是否诱发目标情绪。

主观评分见每位被试的 `Data/subXXX/After_remarks.mat`。对第 i 段视频，`After_remark{i}.score` 为 12 项评分：
`Joy`（喜悦）、`Tenderness`（温情）、`Inspiration`（激励）、`Amusement`（娱乐）、`Anger`（愤怒）、`Disgust`（厌恶）、`Fear`（恐惧）、`Sadness`（悲伤）、`Arousal`（唤醒）、`Valence`（效价）、`Familiarity`（熟悉度）、`Liking`（喜欢度）。
`After_remark{i}.vid` 为该段视频编号，详见 `Stimuli_info.xlsx`。

**EEG_Correlation_Analysis.py**
计算相对频谱功率与主观情绪评分的 Pearson 相关，展示对应神经激活模式。对每段 30 秒 EEG：在关注频段（δ 1–4、θ 4–8、α 8–14、β 14–30、γ 30–47 Hz）上，对每个 1 秒片段做傅里叶变换后平均。因 28 段视频均有各情绪项评分，对每位被试在某一情绪项的 28 个评分与其 28 段相对功率做相关，并在所有电极上重复；展示跨被试平均相关系数地形图。

**pos.npy**：电极位置。

## 分类验证（Classification_validation）

### SVM 分析

分类验证分两部分：（1）正/负情绪二分类，便于与既往研究对比；（2）九类情绪分类（愤怒、厌恶、恐惧、悲伤、中性、娱乐、激励、喜悦、温情），检验是否支持更细粒度识别。分类在 **1 秒**时间尺度上进行。

使用经典 **DE + SVM**：被试内与跨被试均做情绪识别。

- **被试内**：对每段正/负视频，90% 作训练、10% 作测试。
- **跨被试**：被试分 10 折（前 9 折各 12 人，第 10 折 15 人）；9 折训练、1 折测试；重复 10 次，取 10 折平均准确率。

相关工具：`io.utils.py`、`reorder_vids.py`、`load_data.py`。

1. 计算 DE 特征`python save_de.py`
2. Running normalization（二分类 `--n-vids 24`；九分类 `--n-vids 28`，下同）`python running_norm_fea.py --n-vids 28`
3. LDS 平滑`python smooth_lds.py --n-vids 28`
4. SVM 分类（被试内 `--subjects-type intra`；留一被试 `--valid-method loo`）`python main_de_svm.py --subjects-type cross --valid-method 10-folds --n-vids 28`
5. 评估集内跨被试准确率（先按被试内算准，再跨被试平均）
   `python main_de_svm.py --train-or-test test`

### CLISA 分析

用 CLISA 做跨被试九类情绪分类。详见：
Shen, X., Liu, X., Hu, X., Zhang, D. & Song, S. Contrastive learning of subject-invariant EEG representations for cross-subject emotion recognition. IEEE Transactions on Affective Computing (2022).

请先将 `Others/Clisa_data.zip` 解压到`Code/Validation/Classification_validation/Clisa_analysis/Clisa_data`。相关文件：`io.utils.py`、`train_utils.py`、`model.py`、`reorder_vids.py`、`simCLR.py` 等。

1. 预训练`python main_pretrain.py --training-fold all`（`all` 为完整 10 折；多卡可如 `--training-fold 5 --gpu-index 5`；二分类加 `--cls 2`）
2. 从 CNN 提取特征`python extract_pretrainFeat.py --cls 9`
3. Running norm`python running_norm.py --cls 9`
4. LDS 平滑`python smooth_lds.py --cls 9`
5. 微调（含 10 折与留一被试）`python main_classify.py --cls 9`
6. 评估跨被试准确率（同样先被试内再平均）
   `python main_classify.py --train-or-test test`

注意：因有 running normalization，数据需按实验中**实际播放顺序**重排。各分类方法目录下提供了含各被试 `After_remarks.mat` 的 `/After_remarks`。画各被试准确率可用 `evl.py`，需自行放入对应 `.csv` 并改路径。

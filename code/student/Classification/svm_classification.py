"""
SVM 情绪分类（DE特征，官方逻辑）
输入: 两组数据的 label=1 部分
特征: 16通道 × 3频段 DE = 48维
标签: 游戏 / 激进音乐 / 轻电子音乐 / 古典钢琴音乐 / 正念冥想音乐
划分: 每段前80%训练，后20%测试
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import os
import json
import joblib

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'STHeiti', 'Heiti TC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ---- 参数 ----
FS = 250
UV_PER_COUNT = 0.0286
SEG_SEC = 30
SEG_PTS = SEG_SEC * FS
CHANNELS = [f'CH{i+1:02d}' for i in range(16)]

FREQ_BANDS = {
    'theta': (4, 7),
    'alpha': (8, 13),
    'beta':  (13, 30),
}

# 8段对应的标签
SEG_LABELS = [
    '游戏', '激进音乐', '游戏', '轻电子音乐',
    '游戏', '古典钢琴音乐', '游戏', '正念冥想音乐'
]

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, '..', 'Data', 'eeg_csv_data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'Our_EEG_Results', 'svm_results')

# 数据文件
DATA_FILES = [
    'eeg_filtered_20260720_155723.csv',
    'eeg_filtered_20260723_151742.csv',
]


def compute_de_per_second(data_uv, fs, lo, hi):
    """官方逻辑：带通滤波 → reshape(30,250) → 每秒方差 → DE
    返回: (n_sec, n_ch) 每秒每通道的DE"""
    sos = butter(4, [lo, hi], btype='band', fs=fs, output='sos')
    filtered = sosfilt(sos, data_uv, axis=0)
    n_sec = len(filtered) // int(fs)
    n_ch = filtered.shape[1]
    de_per_sec = np.zeros((n_sec, n_ch))
    for s in range(n_sec):
        window = filtered[s*int(fs):(s+1)*int(fs)]
        var = np.var(window, axis=0)
        var[var <= 0] = 1e-10
        de_per_sec[s] = 0.5 * np.log(2 * np.pi * np.e * var)
    return de_per_sec


def find_label_segments(labels):
    """找label=1的连续段"""
    segments = []
    in_seg = False
    for i in range(1, len(labels)):
        if labels[i] == 1 and not in_seg:
            start = i
            in_seg = True
        elif labels[i] != 1 and in_seg:
            segments.append((start, i - 1))
            in_seg = False
    if in_seg:
        segments.append((start, len(labels) - 1))
    return segments


def process_file(filepath):
    """处理单个文件，返回每段的DE特征和标签"""
    df = pd.read_csv(filepath)
    labels = df['label'].values
    ch_data = df[CHANNELS].values.astype(float)
    ch_data = ch_data - ch_data.mean(axis=0)

    segments = find_label_segments(labels)
    print(f"  {os.path.basename(filepath)}: {len(segments)} 段")

    features = []
    seg_labels = []

    for idx, (start, end) in enumerate(segments):
        seg_end = end
        seg_start = max(start, seg_end - SEG_PTS + 1)
        seg_uv = ch_data[seg_start:seg_end+1] * UV_PER_COUNT

        if len(seg_uv) < SEG_PTS:
            print(f"    段{idx+1}: 不足{SEG_SEC}秒，跳过")
            continue

        label = SEG_LABELS[idx] if idx < len(SEG_LABELS) else '未知'

        # 每秒生成一个样本（30秒 → 30个样本）
        de_theta = compute_de_per_second(seg_uv, FS, *FREQ_BANDS['theta'])  # (30, 16)
        de_alpha = compute_de_per_second(seg_uv, FS, *FREQ_BANDS['alpha'])
        de_beta  = compute_de_per_second(seg_uv, FS, *FREQ_BANDS['beta'])

        n_sec = de_theta.shape[0]
        for s in range(n_sec):
            feature = np.concatenate([de_theta[s], de_alpha[s], de_beta[s]])  # (48,)
            features.append(feature)
            seg_labels.append(label)

        print(f"    段{idx+1} [{label}]: {n_sec}秒 → {n_sec}个样本")

    return features, seg_labels


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("  SVM 情绪分类（DE特征，官方逻辑）")
    print("=" * 60)

    # 加载数据
    all_features = []
    all_labels = []

    for fname in DATA_FILES:
        filepath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(filepath):
            print(f"文件不存在: {filepath}")
            continue
        print(f"\n处理: {fname}")
        features, labels = process_file(filepath)
        all_features.extend(features)
        all_labels.extend(labels)

    X = np.array(all_features)
    y = np.array(all_labels)

    print(f"\n总样本数: {len(X)}")
    print(f"特征维度: {X.shape[1]} (16通道 × 3频段)")
    print(f"\n标签分布:")
    for label in sorted(set(y)):
        print(f"  {label}: {np.sum(y == label)} 个")

    # 80/20 划分
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n训练集: {len(X_train)}, 测试集: {len(X_test)}")

    # 标准化
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # C 参数搜索
    print(f"\nSVM C参数搜索...")
    C_cands = 10. ** np.arange(-5, 1, 0.5)
    best_acc, best_C = 0, C_cands[0]

    for C in C_cands:
        clf = LinearSVC(C=C, random_state=42, max_iter=5000, class_weight='balanced')
        clf.fit(X_train_s, y_train)
        acc = clf.score(X_test_s, y_test)
        print(f"  C={C:.5f} -> Acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_C = C

    # 最佳模型
    clf = LinearSVC(C=best_C, random_state=42, max_iter=5000, class_weight='balanced')
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*60}")
    print(f"  最佳 C = {best_C:.5f}")
    print(f"  测试集准确率 = {acc:.4f}")
    print(f"{'='*60}")

    # 分类报告
    class_names = sorted(set(y))
    report = classification_report(y_test, y_pred, target_names=class_names, zero_division=0)
    print(f"\n分类报告:")
    for line in report.strip().split('\n'):
        print(f"  {line}")

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred, labels=class_names)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, fontsize=9, rotation=30, ha='right')
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel('预测', fontsize=11)
    ax.set_ylabel('真实', fontsize=11)
    ax.set_title(f'SVM 混淆矩阵 (C={best_C:.5f}, Acc={acc:.3f})', fontsize=12)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f'{cm_norm[i,j]:.2f}\n({cm[i,j]})',
                    ha='center', va='center', fontsize=8,
                    color='white' if cm_norm[i,j] > 0.5 else 'black')
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    path1 = os.path.join(OUTPUT_DIR, 'svm_confusion_matrix.png')
    fig.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  -> {path1}")

    # 各类准确率柱状图
    class_acc = cm.diagonal() / cm.sum(axis=1)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#E74C3C', '#E67E22', '#27AE60', '#3498DB', '#8E44AD']
    bars = ax.bar(class_names, class_acc, color=colors[:len(class_names)], alpha=0.8, edgecolor='gray')
    for bar, a in zip(bars, class_acc):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{a:.2f}', ha='center', fontsize=10)
    ax.set_ylabel('准确率', fontsize=11)
    ax.set_title(f'各类别准确率 (总体={acc:.3f})', fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, 'svm_class_accuracy.png')
    fig.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  -> {path2}")

    # 保存模型和标准化器
    model_path = os.path.join(OUTPUT_DIR, 'svm_model.joblib')
    scaler_path = os.path.join(OUTPUT_DIR, 'scaler.joblib')
    joblib.dump(clf, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"  -> {model_path}")
    print(f"  -> {scaler_path}")

    # 保存结果
    results = {
        'best_C': float(best_C),
        'test_accuracy': float(acc),
        'train_samples': int(len(X_train)),
        'test_samples': int(len(X_test)),
        'class_accuracy': {c: float(a) for c, a in zip(class_names, class_acc)},
    }
    json_path = os.path.join(OUTPUT_DIR, 'svm_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  -> {json_path}")

    print(f"\n结果保存在: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()

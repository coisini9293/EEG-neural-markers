"""
FACED 数据集二分类（被试内）
方法: DE特征 + LDS平滑 + 通道标准化 + 多模型对比
模型: SVM / CNN / RNN / LSTM / SNN
标签: 负面 vs 正面（排除中性）
"""

import numpy as np
import pickle
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import snntorch as snn
from snntorch import surrogate
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import json
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['PingFang SC', 'STHeiti', 'Heiti TC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ---- 参数 ----
SEED       = 42
BATCH_SIZE = 64
EPOCHS     = 50
LR         = 0.0005
C_CANDS    = 10. ** np.arange(-5, 1, 0.5)
FILT_LEN   = 3

# 路径
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DE_DIR     = os.path.join(BASE_DIR, 'EEG/EEG_Features/DE')
OUTPUT_DIR = os.path.join(BASE_DIR, 'emotion_classification')

# 标签
TENSE_IDX = list(range(12))
RELAX_IDX = list(range(16, 28))
LABELS    = np.array([0]*12 + [1]*12)
CLASS_NAMES = ['负面', '正面']


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def smooth_moving_average(data, filtLen):
    """LDS 平滑"""
    if filtLen == 1:
        return data
    n_ch, n_points = data.shape
    smoothed = np.zeros_like(data)
    for i in range(n_points):
        start = max(0, i - filtLen // 2)
        end = min(n_points, i + filtLen // 2 + 1)
        smoothed[:, i] = np.mean(data[:, start:end], axis=1)
    return smoothed


def load_all_de():
    files = sorted([f for f in os.listdir(DE_DIR) if f.endswith('.pkl')])
    all_data = []
    for fname in files:
        with open(os.path.join(DE_DIR, fname), 'rb') as f:
            data = pickle.load(f)
            selected = np.concatenate([data[TENSE_IDX], data[RELAX_IDX]], axis=0)
            all_data.append(selected)
    return np.array(all_data), files


def preprocess_subject(sub_data, filt_len=FILT_LEN):
    """单个被试预处理：通道标准化 + LDS平滑"""
    n_vid, n_ch, n_sec, n_bands = sub_data.shape
    # (24, 32, 30, 5) → (720, 160)
    data = sub_data.transpose(0, 2, 1, 3).reshape(n_vid * n_sec, n_ch * n_bands)

    # 通道标准化
    for ch in range(data.shape[1]):
        ch_data = data[:, ch]
        m, s = ch_data.mean(), ch_data.std()
        if s > 0:
            data[:, ch] = (ch_data - m) / s

    # LDS 平滑
    data_t = data.T
    for vid in range(n_vid):
        start, end = vid * n_sec, (vid + 1) * n_sec
        data_t[:, start:end] = smooth_moving_average(data_t[:, start:end], filt_len)
    return data_t.T


def prepare_data(all_data):
    n_sub = all_data.shape[0]
    all_X, all_y, all_sub = [], [], []
    for i in range(n_sub):
        X = preprocess_subject(all_data[i])
        y = np.tile(LABELS, 30)
        all_X.append(X)
        all_y.append(y)
        all_sub.extend([i] * len(y))
    return np.concatenate(all_X), np.concatenate(all_y), np.array(all_sub)


def split_within_subject(X, y, subjects):
    """
    被试内划分（视频级别，保持30秒完整性）
    X: (n_sub*720, 160) = (n_sub*24视频*30秒, 160)
    """
    n_sub = np.max(subjects) + 1
    n_sec = 30
    n_vid = 24

    X_train_all, X_val_all, y_train_all, y_val_all = [], [], [], []

    for sub in range(n_sub):
        mask = subjects == sub
        X_sub = X[mask]  # (720, 160)
        y_sub = y[mask]  # (720,)

        # 按视频划分（每个视频30秒）
        X_vids = X_sub.reshape(n_vid, n_sec, -1)  # (24, 30, 160)
        y_vids = y_sub.reshape(n_vid, n_sec)[:, 0]  # (24,) 每个视频取一个标签

        # 80/20划分（视频级别）
        vid_idx = np.arange(n_vid)
        tr_idx, va_idx = train_test_split(
            vid_idx, test_size=0.2, random_state=SEED, stratify=y_vids)

        X_train_all.append(X_vids[tr_idx].reshape(-1, X_sub.shape[1]))  # (19*30, 160)
        X_val_all.append(X_vids[va_idx].reshape(-1, X_sub.shape[1]))    # (5*30, 160)
        y_train_all.append(y_sub.reshape(n_vid, n_sec)[tr_idx].reshape(-1))
        y_val_all.append(y_sub.reshape(n_vid, n_sec)[va_idx].reshape(-1))

    return (np.concatenate(X_train_all), np.concatenate(X_val_all),
            np.concatenate(y_train_all), np.concatenate(y_val_all))


# ============================================================
#  模型（融合 faced 架构）
# ============================================================

class FacedCNN(nn.Module):
    """
    空间-时间分离 CNN（对齐 faced ConvNet）
    输入: (batch, 160) 展平的特征
    """
    def __init__(self, n_ch=32, n_bands=5, n_classes=2):
        super().__init__()
        n_features = n_ch * n_bands  # 160
        self.fc = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.fc(x)


class FacedCNN_Temporal(nn.Module):
    """
    空间-时间分离 CNN（时序版本）
    输入: (batch, 30, 160) 按秒的特征序列
    """
    def __init__(self, n_ch=32, n_bands=5, n_classes=2):
        super().__init__()
        n_features = n_ch * n_bands
        # 时间维度卷积
        self.time_conv = nn.Sequential(
            nn.Conv1d(n_features, 128, kernel_size=5, padding=2),
            nn.ELU(),
            nn.AdaptiveAvgPool1d(1),  # 池化到1个时间步
        )
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        # x: (batch, 30, 160) → (batch, 160, 30) for Conv1d
        x = x.permute(0, 2, 1)
        x = self.time_conv(x)
        x = x.squeeze(-1)
        return self.fc(x)


class FacedRNN(nn.Module):
    """RNN（对齐 faced）"""
    def __init__(self, n_ch=32, n_bands=5, n_classes=2):
        super().__init__()
        n_features = n_ch * n_bands
        self.rnn = nn.RNN(n_features, 128, 2, batch_first=True, dropout=0.3)
        self.fc = nn.Sequential(
            nn.Linear(128, 64), nn.ELU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        # x: (batch, 30, 160)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :])


class FacedLSTM(nn.Module):
    """LSTM（对齐 faced）"""
    def __init__(self, n_ch=32, n_bands=5, n_classes=2):
        super().__init__()
        n_features = n_ch * n_bands
        self.lstm = nn.LSTM(n_features, 128, 2, batch_first=True, dropout=0.3, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(256, 64), nn.ELU(), nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class FacedSNN(nn.Module):
    """
    脉冲神经网络（SNN）
    使用 Leaky Integrate-and-Fire (LIF) 神经元
    输入: (batch, 30, 160) 时序特征
    """
    def __init__(self, n_ch=32, n_bands=5, n_classes=2, num_steps=30):
        super().__init__()
        n_features = n_ch * n_bands  # 160
        self.num_steps = num_steps

        # 脉冲神经元参数
        beta = 0.9  # 膜电位衰减系数

        self.fc1 = nn.Linear(n_features, 128)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())

        self.fc2 = nn.Linear(128, 64)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())

        self.fc3 = nn.Linear(64, n_classes)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=surrogate.fast_sigmoid())

    def forward(self, x):
        # x: (batch, 30, 160)
        batch_size = x.shape[0]

        # 初始化膜电位
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()

        # 记录输出脉冲
        spk3_rec = []
        mem3_rec = []

        # 逐时间步处理
        for step in range(self.num_steps):
            x_step = x[:, step, :]  # (batch, 160)

            cur1 = self.fc1(x_step)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            cur3 = self.fc3(spk2)
            spk3, mem3 = self.lif3(cur3, mem3)

            spk3_rec.append(spk3)
            mem3_rec.append(mem3)

        # 输出: 脉冲计数（时间步求和）
        spk3_stack = torch.stack(spk3_rec, dim=0)  # (30, batch, 2)
        output = spk3_stack.sum(dim=0)  # (batch, 2)

        return output


# ============================================================
#  训练
# ============================================================

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total


def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            out = model(X)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(y.numpy())
    return np.array(preds), np.array(labels)


def train_dl_model(ModelClass, model_name, train_loader, val_loader, y_train, device, input_type='flat'):
    """训练深度学习模型"""
    model = ModelClass().to(device)
    counts = np.bincount(y_train, minlength=2).astype(float)
    weights = torch.FloatTensor(1.0 / counts).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_acc, best_state = 0, None
    pbar = tqdm(range(EPOCHS), desc=f'  {model_name}', ncols=80, leave=True)
    for epoch in pbar:
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        preds, labels = evaluate(model, val_loader, device)
        val_acc = accuracy_score(labels, preds)
        scheduler.step()
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = model.state_dict().copy()
        pbar.set_postfix(loss=f'{train_loss:.4f}', trn=f'{train_acc:.3f}', val=f'{val_acc:.3f}')

    model.load_state_dict(best_state)
    preds, labels = evaluate(model, val_loader, device)
    return model, preds, labels, best_acc


# ============================================================
#  可视化
# ============================================================

def plot_confusion_matrix(labels, preds, title, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    ax.set_title(f'{title} (Acc={accuracy_score(labels, preds):.3f})')
    ax.set_xlabel('预测'); ax.set_ylabel('真实')
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_accuracy_comparison(results, output_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(results.keys())
    accs = [results[n]['acc'] for n in names]
    colors = ['#F39C12', '#E74C3C', '#3498DB', '#2ECC71']
    bars = ax.bar(names, accs, color=colors[:len(names)], alpha=0.8, edgecolor='gray')
    ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='随机猜测')
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.01,
                f'{acc:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_ylabel('准确率'); ax.set_title('模型准确率对比')
    ax.set_ylim(0, 1.0); ax.legend(); ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'accuracy_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


# ============================================================
#  主流程
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    set_seed(SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else
                          'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"设备: {device}")

    # 加载数据
    print("\n加载 DE 数据...")
    all_data, files = load_all_de()
    print(f"  被试数: {all_data.shape[0]}, 数据维度: {all_data.shape}")

    print("\n预处理（LDS平滑 + 通道标准化）...")
    X, y, subjects = prepare_data(all_data)
    print(f"  总样本数: {len(X)}, 特征维度: {X.shape[1]}")

    # 被试内划分
    X_train, X_val, y_train, y_val = split_within_subject(X, y, subjects)
    print(f"\n数据划分:")
    print(f"  训练集: {len(X_train)} (负面:{(y_train==0).sum()}, 正面:{(y_train==1).sum()})")
    print(f"  验证集: {len(X_val)} (负面:{(y_val==0).sum()}, 正面:{(y_val==1).sum()})")

    results = {}

    # 1. SVM
    print("\n训练 SVM...", end=" ", flush=True)
    best_acc_svm, best_C = 0, C_CANDS[0]
    for C in C_CANDS:
        clf = LinearSVC(C=C, random_state=SEED, max_iter=5000)
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_val, clf.predict(X_val))
        if acc > best_acc_svm:
            best_acc_svm = acc
            best_C = C
    clf = LinearSVC(C=best_C, random_state=SEED, max_iter=5000)
    clf.fit(X_train, y_train)
    svm_preds = clf.predict(X_val)
    print(f"Acc={best_acc_svm:.4f} (C={best_C:.5f})")
    results['SVM'] = {'acc': best_acc_svm, 'preds': svm_preds, 'labels': y_val}

    # 2. 深度学习模型（时序输入: 每秒一个特征向量）
    # 重塑为 (n_samples, 30秒, 160特征)
    X_train_seq = X_train.reshape(-1, 30, X_train.shape[1])
    X_val_seq = X_val.reshape(-1, 30, X_val.shape[1])
    y_train_seq = y_train[::30]  # 每30秒一个标签
    y_val_seq = y_val[::30]

    X_train_t = torch.FloatTensor(X_train_seq)
    y_train_t = torch.LongTensor(y_train_seq)
    X_val_t = torch.FloatTensor(X_val_seq)
    y_val_t = torch.LongTensor(y_val_seq)
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=BATCH_SIZE)

    # CNN（空间-时间分离）
    _, cnn_preds, cnn_labels, cnn_acc = train_dl_model(
        FacedCNN_Temporal, 'CNN', train_loader, val_loader, y_train_seq, device)
    results['CNN'] = {'acc': cnn_acc, 'preds': cnn_preds, 'labels': cnn_labels}

    # RNN
    _, rnn_preds, rnn_labels, rnn_acc = train_dl_model(
        FacedRNN, 'RNN', train_loader, val_loader, y_train_seq, device)
    results['RNN'] = {'acc': rnn_acc, 'preds': rnn_preds, 'labels': rnn_labels}

    # LSTM
    _, lstm_preds, lstm_labels, lstm_acc = train_dl_model(
        FacedLSTM, 'LSTM', train_loader, val_loader, y_train_seq, device)
    results['LSTM'] = {'acc': lstm_acc, 'preds': lstm_preds, 'labels': lstm_labels}

    # SNN
    _, snn_preds, snn_labels, snn_acc = train_dl_model(
        FacedSNN, 'SNN', train_loader, val_loader, y_train_seq, device)
    results['SNN'] = {'acc': snn_acc, 'preds': snn_preds, 'labels': snn_labels}

    # 结果
    print(f"\n{'='*55}")
    print(f"  {'模型':<6} {'准确率':>8} {'随机猜测':>8}")
    print(f"{'='*55}")
    for name, r in results.items():
        print(f"  {name:<6} {r['acc']:>8.4f} {'0.5000':>8}")
    print(f"{'='*55}")

    # 分类报告
    for name, r in results.items():
        print(f"\n[{name}]")
        report = classification_report(r['labels'], r['preds'], target_names=CLASS_NAMES, zero_division=0)
        for line in report.strip().split('\n'):
            print(f"  {line}")

    # 可视化
    print("\n生成可视化...")
    for name, r in results.items():
        path = os.path.join(OUTPUT_DIR, f'confusion_{name}.png')
        plot_confusion_matrix(r['labels'], r['preds'], name, path)

    plot_accuracy_comparison(results, OUTPUT_DIR)

    # 保存
    summary = {name: float(r['acc']) for name, r in results.items()}
    with open(os.path.join(OUTPUT_DIR, 'results.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n结果保存在: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()

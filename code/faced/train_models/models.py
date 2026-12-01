"""CNN / LSTM / RNN 模型定义。"""

from __future__ import annotations

import torch
from torch import nn


class EEGCNN(nn.Module):
    """功能：把 (通道 × 频段) 当作 2D 图做卷积分类。"""

    def __init__(self, n_channels: int, n_bands: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # MPS 要求自适应池化输出能整除输入；用 (1,1) 全局池化最稳
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(32, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )
        self.n_channels = n_channels
        self.n_bands = n_bands

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, Bands) -> (B, 1, C, Bands)
        if x.ndim == 3:
            x = x.unsqueeze(1)
        return self.net(x)


class EEGLSTM(nn.Module):
    """功能：以通道为时间步、频段为特征的 LSTM 分类器。"""

    def __init__(
        self,
        n_channels: int,
        n_bands: int,
        n_classes: int,
        hidden: int = 64,
        num_layers: int = 2,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_bands,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.3 if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        direction = 2 if bidirectional else 1
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden * direction, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, Bands)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class EEGRNN(nn.Module):
    """功能：以通道为时间步的普通 RNN 分类器。"""

    def __init__(
        self,
        n_channels: int,
        n_bands: int,
        n_classes: int,
        hidden: int = 64,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.rnn = nn.RNN(
            input_size=n_bands,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            nonlinearity="tanh",
            dropout=0.3 if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :])


def build_model(
    name: str,
    n_channels: int,
    n_bands: int,
    n_classes: int,
) -> nn.Module:
    """功能：按名称构建模型。"""
    key = name.lower()
    if key == "cnn":
        return EEGCNN(n_channels, n_bands, n_classes)
    if key == "lstm":
        return EEGLSTM(n_channels, n_bands, n_classes)
    if key == "rnn":
        return EEGRNN(n_channels, n_bands, n_classes)
    raise ValueError(f"未知模型: {name}")

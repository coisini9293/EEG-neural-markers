# EEG 音乐安抚验证实验台（单一主实验版）

本地优先、零构建的 16 通道脑电实验前端，专为 **L9 正交代表曲 × 静默对照（9 人 × 4 轮平衡排班）** 设计。

## 启动方式

Web Serial API 要求通过 `localhost` 或 `HTTPS` 打开（勿用 `file://`），推荐使用最新版 **Chrome** 或 **Edge**。

```bash
cd code/eeg_lab
./serve.sh
```

打开浏览器访问：

- **正式实验入口**：http://localhost:8765/
- **全自动端到端自检**：http://localhost:8765/?test=1

## 目录结构

```
code/eeg_lab/
  index.html        单一主实验页
  app.js            4 轮状态机、实时诊断、JSON + 16 通道原始 CSV 导出
  l9_config.js      9 首锁定 L9 代表曲元数据 + S01–S09 平衡排班表
  music/            9 首纯线性响度归一化（-22.5 dBFS）MP3
  shared/
    serial.js       ESP32-S3 52 字节二进制帧解析（支持 LE/BE 与 CSV 兼容）
    signal.js       16 通道 50 Hz 陷波、削顶/平线坏道剔除、在线 SNR/β/α/α_rel
    audio.js        严格本地 MP3 播放与 HEAD 开跑前预检
    stai.js         STAI-6 状态焦虑简表
    storage.js      IndexedDB 持久化 + JSON / CSV 双导出
    ui.js / styles.css
  serve.sh
```

## 硬件串口协议说明（ESP32-S3 接收棒）

- **默认波特率**：`921600` bps（8N1）
- **接收缓冲**：`bufferSize = 65536`（避免 13 KB/s 高速流在默认 255B 缓冲下溢出丢帧）
- **DTR 控制**：打开串口后主动拉高 `DTR = true`（确保 ESP32-S3 原生 USB-CDC 的 `Serial.availableForWrite() > 0`）
- **52 字节二进制帧结构**：
  - 帧头 2 字节：`0xAB 0xCD`
  - 载荷 48 字节：16 通道 × 24-bit 有符号整数（默认小端 LE，匹配新版固件；如板子刷的是 20260722 旧版大端固件，可在页面下拉框一键切 `52B 二进制 · 大端 BE`）
  - 帧尾 2 字节：`0xDC 0xBA`
- **现场排障**：右侧栏实时展示「有效帧率 Hz / 有效帧数 / 接收字节 / 错帧滑移字节 / 16 通道健康灯 / 最近 24 字节 Hex 预览」，接上设备后 1 秒即可判断是否正常锁帧。

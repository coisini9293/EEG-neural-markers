#include "LH001_99.h"
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

#define SAMPLE_RATE 250
#define ENABLE_USB_DIAGNOSTICS 0
// 安全调试档：真实记录在 REF 接回后仍有很大的公共负直流偏置。
// 先用 1 倍增益避免削顶；确认 REF/RLD 居中且连续记录无 rail 后，
// 再按 1 -> 2 -> 3 -> 4 的顺序提高，不能用数字滤波掩盖模拟饱和。
#define EEG_PGA_GAIN ENUM_LH001_99_PGA_PGAGAIN_1

volatile uint8_t ch_cnt = 0;   // 通道计数器
uint32_t adc_code;             // 电压值编码
int32_t eeg_data_16[16];       // 16通道EEG数据缓冲区
ADC_DATA_NOFIFO_t eeg_dat[2];  // 单次采样EEG数据缓冲区

unsigned long currentTime = 0;  // 当前系统时间

// 采样数据结构
struct SampleData {
  long channelData[16];     // 通道数据(1-8)
  unsigned long timestamp;  // 采样时间
};

// 添加BLE相关变量
BLECharacteristic *pCharacteristic;
bool deviceBLEConnected = false;
const int DATA_PACKET_SIZE = 52;
// 4 帧 = 208 字节，可放入协商后的 247-byte MTU（通知有效载荷 244 字节）。
// 原版 9 帧 = 468 字节只有在实际 MTU >= 471 时才安全。
const int BLE_BUFFER_PACKETS = 4;                                   // 缓冲区可以存储的数据包数量
const int BLE_BUFFER_SIZE = DATA_PACKET_SIZE * BLE_BUFFER_PACKETS;  // 总缓冲区大小
uint8_t bleBuffer[BLE_BUFFER_SIZE];                                 // BLE发送缓冲区
uint16_t bleBufferIndex = 0;                                        // 当前缓冲区写入位置
unsigned long lastBleSendTime = 0;                                  // 上次发送时间
const unsigned long BLE_SEND_TIMEOUT = 20;                          // 20ms超时发送

const int BUFFER_SIZE = 512;                    // 数据环形缓冲区大小
volatile SampleData sampleBuffer[BUFFER_SIZE];  // 采样数据缓冲区
volatile uint16_t writeIndex = 0;               // 写入位置
volatile uint16_t readIndex = 0;                // 读取位置
volatile bool bufferOverflow = false;           // 缓冲区溢出标志
volatile unsigned long completedSampleCount = 0;
volatile unsigned long exactRailValueCount = 0;

// 检查以下寄存器以获取配置信息
REG_DUMP_t reg[] = {
  { ADDR_LH001_99_PGAGAIN, 0, "ADDR_LH001_99_PGAGAIN" },
  { ADDR_LH001_99_CONFIG1, 0, "ADDR_LH001_99_CONFIG1" },
  { ADDR_LH001_99_ADCCTRL, 0, "ADDR_LH001_99_ADCCTRL" },
  { ADDR_LH001_99_ADCCHCON, 0, "ADDR_LH001_99_ADCCHCON" },
  { ADDR_LH001_99_LOCON3, 0, "ADDR_LH001_99_LOCON3" },
  { ADDR_LH001_99_RLDCON, 0, "ADDR_LH001_99_RLDCON" },
  { ADDR_LH001_99_BUFCON, 0, "ADDR_LH001_99_BUFCON" },
  { ADDR_LH001_99_PGACTRL, 0, "ADDR_LH001_99_PGACTRL" },
  { ADDR_LH001_99_PGACTRL1, 0, "ADDR_LH001_99_PGACTRL1" },
  { ADDR_LH001_99_SPICTRL, 0, "ADDR_LH001_99_SPICTRL" },
  { ADDR_LH001_99_CHIPID, 0, "ADDR_LH001_99_CHIPID" },
};

// 添加新的全局变量
volatile unsigned long lastSampleTime = 0;                 // 上次采样开始时间
const unsigned long SAMPLE_INTERVAL = 1000 / SAMPLE_RATE;  // 采样间隔(ms)
volatile bool samplingEnabled = false;                     // 一轮8通道扫描正在进行
volatile unsigned long timerOverrunCount = 0;              // 上轮未完成时到来的定时器次数
volatile unsigned long packetCount = 0;                    // 发包计数
volatile unsigned long lastPacketTime = 0;                 // 上次发包时间
volatile float currentPacketRate = 0.0;                    // 当前发包速率

hw_timer_t *timer = NULL;

void ARDUINO_ISR_ATTR onTimer() {
  // 不允许4ms定时器在上一轮8通道扫描尚未完成时重启ADC。
  if (samplingEnabled) {
    timerOverrunCount++;
    return;
  }
  ch_cnt = 0;
  samplingEnabled = true;
  lh001_99_adc_go();  // 启动新一轮采样
}

void lh001_99_init() {
  LH001_99_ADC_INIT_t adc_init;
  LH001_99_PGA_INIT_t pga_init;
  LH001_99_LEADOFF_t leadoff_init;
  uint8_t val;

  LH001_99_Spi_Init();
  lh001_99_sw_reset();
  lh001_99_adc_stop();
  lh001_99_spi_daisy_mode(1);

  //  leadoff_init.threshold = LH001_99_LEADOFF_DELTA_10;
  //  leadoff_init.current = LH001_99_LEADOFF_CURRENT_SOURCE_25nA;
  //  leadoff_init.sink_cfg = LH001_99_LEADOFF_SINK_AIN0_1;
  //  leadoff_init.source_cfg = LH001_99_LEADOFF_SOURCE_CLOSE;
  //  leadoff_init.rld_sink_en = 1;
  //  leadoff_init.ain0_detect_en = 1;
  //  leadoff_init.ain1_detect_en = 1;
  //  leadoff_init.rld_detect_en = 1;
  //  lh001_99_leadoff_init(&leadoff_init);

  lh001_99_rld_init(1, ENUM_LH001_99_RLD_REF_AVDD_DIV2,
                    ENUM_LH001_99_RLD_CHOP_FMOD_DIV32);

  pga_init.gain = EEG_PGA_GAIN;
  pga_init.pga_bypass = 0;
  pga_init.power_mode = ENUM_LH001_99_PGA_POWER_HP;
  pga_init.comm_sense_en = 1;
  pga_init.pga_chop = ENUM_LH001_99_PGA_CHOP_DIV16;
  lh001_99_pga_init(&pga_init);

  adc_init.Fmodclk = ENUM_LH001_99_ADC_FMODCLK_512K;
  adc_init.oversample_rate = ENUM_LH1299_ADC_DR_DIV64;
  adc_init.conv_mode = ENUM_LH001_99_ADC_SINGLE;
  adc_init.ref_sel = ENUM_LH001_99_ADC_REF_2V5;
  lh001_99_adc_init(&adc_init);

  lh001_99_adc_channel(ENUM_LH001_99_ADCCHP_AIN0, ENUM_LH001_99_ADCCHN_RLDIN);
}

// 添加BLE服务回调类
class MyServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *pServer) {
    deviceBLEConnected = true;
    bleBufferIndex = 0;
    lastBleSendTime = millis();
  };

  void onDisconnect(BLEServer *pServer) {
    deviceBLEConnected = false;
    bleBufferIndex = 0;
    // ESP32 BLE 断开连接后不会可靠地自动恢复广播。
    pServer->startAdvertising();
  }
};

// 添加BLE初始化函数
void initializeBLE() {
  Serial.println("开始初始化BLE设备...");  // 添加调试信息
  BLEDevice::init("ESP32 EEG Device");
  BLEDevice::setMTU(247);
  BLEServer *pServer = BLEDevice::createServer();
  pServer->setCallbacks(new MyServerCallbacks());

  BLEService *pService = pServer->createService(BLEUUID("6E40001B-B5A3-F393-E0A9-E50E24DCCA9E"));

  pCharacteristic = pService->createCharacteristic(
    BLEUUID("6E40001C-B5A3-F393-E0A9-E50E24DCCA9E"),
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_WRITE | BLECharacteristic::PROPERTY_NOTIFY | BLECharacteristic::PROPERTY_INDICATE);

  pCharacteristic->addDescriptor(new BLE2902());
  pService->start();
  pServer->getAdvertising()->start();

  Serial.println("BLE设备初始化成功");  // 添加调试信息
}

static inline void appendInt24LittleEndian(uint8_t *dst, int32_t value) {
  const uint32_t raw = ((uint32_t)value) & 0x00FFFFFFu;
  dst[0] = raw & 0xFF;
  dst[1] = (raw >> 8) & 0xFF;
  dst[2] = (raw >> 16) & 0xFF;
}

// 添加新的函数用于BLE数据打包和发送
void packAndSendBLEData(const long *channelData) {
  if (!deviceBLEConnected) {
    return;
  }

  // Serial.printf("打包数据，当前缓冲区位置: %d\n", bleBufferIndex);

  const uint8_t FRAME_HEADER[] = { 0xAB, 0xCD };
  const uint8_t FRAME_FOOTER[] = { 0xDC, 0xBA };

  // 添加帧头
  memcpy(&bleBuffer[bleBufferIndex], FRAME_HEADER, 2);
  bleBufferIndex += 2;

  // 打包通道数据
  for (int i = 0; i <= 15; i++) {
    appendInt24LittleEndian(&bleBuffer[bleBufferIndex], (int32_t)channelData[i]);
    bleBufferIndex += 3;
  }

  // 添加帧尾
  memcpy(&bleBuffer[bleBufferIndex], FRAME_FOOTER, 2);
  bleBufferIndex += 2;

  // 缓冲区满时发送数据
  if (bleBufferIndex >= BLE_BUFFER_SIZE) {
    unsigned long currentPacketTime = millis();
    packetCount++;

    // 计算发包时间间隔和速率（不在采集期间逐包打印，避免调度扰动）
    if (lastPacketTime != 0) {
      unsigned long timeDiff = currentPacketTime - lastPacketTime;
      currentPacketRate = 1000.0f / timeDiff;  // 计算每秒发包速率
    }
    lastPacketTime = currentPacketTime;

    pCharacteristic->setValue(bleBuffer, BLE_BUFFER_SIZE);
    pCharacteristic->notify();
    bleBufferIndex = 0;
    lastBleSendTime = millis();
  }
}

// BLE缓冲区剩余数据发送函数
void sendBLEBufferData() {
  if (deviceBLEConnected && bleBufferIndex > 0) {
    uint16_t packetsToSend = bleBufferIndex / DATA_PACKET_SIZE;
    if (packetsToSend > 0) {
      uint16_t bytesToSend = packetsToSend * DATA_PACKET_SIZE;
      pCharacteristic->setValue(bleBuffer, bytesToSend);
      pCharacteristic->notify();

      // 移动剩余数据到缓冲区开始
      if (bleBufferIndex > bytesToSend) {
        memmove(bleBuffer, &bleBuffer[bytesToSend], bleBufferIndex - bytesToSend);
      }
      bleBufferIndex -= bytesToSend;
    }
  }
}

// 在中断服务函数中添加计数器
volatile unsigned long interruptCount = 0;  // 添加中断计数器
// 中断服务函数
void IRAM_ATTR drdyInterrupt() {
  if (!samplingEnabled) {
    return;  // 如果采样未使能，直接返回
  }

  interruptCount++;
  uint16_t nextWriteIndex = (writeIndex + 1) % BUFFER_SIZE;

  if (nextWriteIndex != readIndex) {
    lh001_99_adc_stop();
    lh001_99_read_data_nofifo_16ch(&eeg_dat[0], (ch_cnt == 7) ? 0 : (ch_cnt + 1), ENUM_LH001_99_ADCCHP_RLDIN);  // 读取当前通道EEG数据

    adc_code = eeg_dat[0].data;  // 读取ADC_1数据
    if (adc_code == 0x00800000u || adc_code == 0x007FFFFFu) exactRailValueCount++;
    if (adc_code & (1 << 23)) {
      sampleBuffer[writeIndex].channelData[ch_cnt] = (int)((0xFFu << 24) | adc_code);
    } else {
      sampleBuffer[writeIndex].channelData[ch_cnt] = (int)adc_code;
    }

    adc_code = eeg_dat[1].data;  // 读取ADC_2数据
    if (adc_code == 0x00800000u || adc_code == 0x007FFFFFu) exactRailValueCount++;
    if (adc_code & (1 << 23)) {
      sampleBuffer[writeIndex].channelData[ch_cnt + 8] = (int)((0xFFu << 24) | adc_code);
    } else {
      sampleBuffer[writeIndex].channelData[ch_cnt + 8] = (int)adc_code;
    }

    if (ch_cnt == 7) {
      sampleBuffer[writeIndex].timestamp = micros();
      ch_cnt = 0;
      writeIndex = nextWriteIndex;
      completedSampleCount++;
      samplingEnabled = false;  // 暂停采样
    } else {
      lh001_99_adc_go();
      ch_cnt = ch_cnt + 1;
    }
  } else {
    bufferOverflow = true;
    lh001_99_adc_stop();
    ch_cnt = 0;
    samplingEnabled = false;
  }
}

void setup() 
{
  setCpuFrequencyMhz(240);  // 设置CPU频率为240MHz

  pinMode(48,OUTPUT);
  digitalWrite(48,HIGH);

  Serial.begin(115200);  // 串口初始化

  initializeBLE();

  // 配置DRDY中断引脚
  pinMode(DRDY_PIN, INPUT);
  attachInterrupt(digitalPinToInterrupt(DRDY_PIN), drdyInterrupt, FALLING);

  printf("**** test start ****\r\n");
  lh001_99_init();                                           // 初始化LH001_99
  lh001_99_reg_dump(reg, sizeof(reg) / sizeof(REG_DUMP_t));  // 打印寄存器信息
  for (uint32_t i = 0; i < sizeof(reg) / sizeof(REG_DUMP_t); i++) {
    printf("%s:0x%x\n", reg[i].reg_name, reg[i].val);  // 打印寄存器信息
  }

  lastSampleTime = millis();  // 初始化采样时间，使用毫秒

  // 给内部参考、RLD回路和电极公共模建立留出稳定时间。
  delay(1000);

  // Set timer frequency to 1Mhz
  timer = timerBegin(1000000);
  timerAttachInterrupt(timer, &onTimer);
  timerAlarm(timer, 1000000 / SAMPLE_RATE, true, 0);
}

void loop() {
  currentTime = millis();

#if ENABLE_USB_DIAGNOSTICS
  static unsigned long lastDebugTime = 0;
  static unsigned long lastCompletedSamples = 0;
  if (currentTime - lastDebugTime >= 1000) {
    unsigned long samplesNow = completedSampleCount;
    Serial.printf("samples/s=%lu timer_overruns=%lu rail_values=%lu ring_overflow=%d ble_packets=%lu\n",
                  samplesNow - lastCompletedSamples,
                  timerOverrunCount,
                  exactRailValueCount,
                  bufferOverflow ? 1 : 0,
                  packetCount);
    lastCompletedSamples = samplesNow;
    lastDebugTime = currentTime;
  }
#endif

  // static unsigned long lastDebugTime = 0;

  // // 每秒打印一次调试信息
  // if (currentTime - lastDebugTime >= 1000) {
  //   Serial.printf("调试信息:\n");
  //   Serial.printf("中断计数: %lu\n", interruptCount);
  //   Serial.printf("写入索引: %d, 读取索引: %d\n", writeIndex, readIndex);
  //   Serial.printf("BLE连接状态: %s\n", deviceBLEConnected ? "已连接" : "未连接");
  //   Serial.printf("BLE缓冲区使用: %d/%d\n", bleBufferIndex, BLE_BUFFER_SIZE);
  //   Serial.printf("总发包数: %lu, 平均发包速率: %.2f Hz\n",
  //                 packetCount,
  //                 (float)packetCount * 1000 / (currentTime - lastPacketTime));
  //   Serial.printf("当前发包速率: %.2f Hz\n", currentPacketRate);
  //   lastDebugTime = currentTime;
  // }

  // 处理缓冲区溢出警告
  if (bufferOverflow) {
    Serial.println("警告：数据缓冲区溢出！");
    bufferOverflow = false;
  }

  // 处理缓冲区中的数据
  while (readIndex != writeIndex) {
    SampleData currentSample;
    memcpy(&currentSample, (const void *)&sampleBuffer[readIndex], sizeof(SampleData));
    packAndSendBLEData(currentSample.channelData);
    readIndex = (readIndex + 1) % BUFFER_SIZE;
  }

  // 检查是否需要强制发送BLE缓冲区数据
  if (deviceBLEConnected && bleBufferIndex > 0) {
    if (currentTime - lastBleSendTime >= BLE_SEND_TIMEOUT) {
      // 发送当前缓冲区中的数据
      sendBLEBufferData();
      lastBleSendTime = currentTime;
    }
  }
}

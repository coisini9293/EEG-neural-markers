#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEUUID.h>
#include <BLEAdvertisedDevice.h>

//BLE服务器UUID
static BLEUUID serviceUUID("6E40001B-B5A3-F393-E0A9-E50E24DCCA9E");
static BLEUUID charUUID("6E40001C-B5A3-F393-E0A9-E50E24DCCA9E");
BLERemoteCharacteristic* pRemoteCharacteristic;
BLEClient* pClient;
bool isConnected = 0;

// BLE回调不能假设USB串口一次能接受整包数据。先整包放入环形缓冲，
// 再由loop按Serial.availableForWrite()排空，避免468字节突发造成部分写入。
const size_t SERIAL_RING_SIZE = 8192;
uint8_t serialRing[SERIAL_RING_SIZE];
volatile size_t serialReadIndex = 0;
volatile size_t serialWriteIndex = 0;
volatile size_t serialBufferedBytes = 0;
volatile uint32_t droppedNotifications = 0;
portMUX_TYPE serialMux = portMUX_INITIALIZER_UNLOCKED;

int scanTime = 5;  //In seconds
BLEScan* pBLEScan;
String deviceName = "ESP32 EEG Device";
String deviceMac = "";

class MyAdvertisedDeviceCallbacks : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice advertisedDevice) {
    if (advertisedDevice.getName().equals(deviceName))
      deviceMac = advertisedDevice.getAddress().toString();
  }
};

class MyClientCallback : public BLEClientCallbacks {
  void onConnect(BLEClient* pclient) {
  };

  void onDisconnect(BLEClient* pclient) {
    isConnected = 0;
  }
};
// 收到服务推送的数据时的回调函数
void NotifyCallback(BLERemoteCharacteristic* pBLERemoteCharacteristic, uint8_t* pData, size_t length, bool isNotify) {
  bool accepted = false;

  portENTER_CRITICAL(&serialMux);
  if (length <= SERIAL_RING_SIZE - serialBufferedBytes) {
    for (size_t i = 0; i < length; ++i) {
      serialRing[serialWriteIndex] = pData[i];
      serialWriteIndex = (serialWriteIndex + 1) % SERIAL_RING_SIZE;
    }
    serialBufferedBytes += length;
    accepted = true;
  }
  if (!accepted) {
    // 丢弃整个BLE通知而不是只写一部分；这样不会人为破坏52字节帧边界。
    droppedNotifications++;
  }
  portEXIT_CRITICAL(&serialMux);
}

void drainSerialRing() {
  uint8_t chunk[256];
  size_t take = 0;

  int writable = Serial.availableForWrite();
  if (writable <= 0) {
    return;
  }

  portENTER_CRITICAL(&serialMux);
  take = serialBufferedBytes;
  if (take > sizeof(chunk)) take = sizeof(chunk);
  if (take > (size_t)writable) take = (size_t)writable;
  for (size_t i = 0; i < take; ++i) {
    chunk[i] = serialRing[serialReadIndex];
    serialReadIndex = (serialReadIndex + 1) % SERIAL_RING_SIZE;
  }
  serialBufferedBytes -= take;
  portEXIT_CRITICAL(&serialMux);

  size_t offset = 0;
  while (offset < take) {
    size_t written = Serial.write(chunk + offset, take - offset);
    if (written == 0) {
      delay(1);
      continue;
    }
    offset += written;
  }
}

bool connectToServer() {
  pClient = BLEDevice::createClient();
  pClient->setClientCallbacks(new MyClientCallback());
  // 连接到BLE服务
  if (!pClient->connect(BLEAddress(deviceMac))) {
    return false;
  }

  // 在connect完成后协商MTU。修订后的采集端每次通知为4×52=208字节，
  // 可装入247-byte MTU的244字节有效载荷。
  if (!pClient->setMTU(247)) {
    pClient->disconnect();
    return false;
  }

  BLERemoteService* pRemoteService = pClient->getService(serviceUUID);
  if (pRemoteService == nullptr) {
    pClient->disconnect();
    return false;
  }

  pRemoteCharacteristic = pRemoteService->getCharacteristic(charUUID);
  if (pRemoteCharacteristic == nullptr) {
    pClient->disconnect();
    return false;
  }

  if (pRemoteCharacteristic->canNotify()) {  // 如果特征值启用了推送则添加推送接收处理
    pRemoteCharacteristic->registerForNotify(NotifyCallback);
  } else {
    pClient->disconnect();
    return false;
  }
  isConnected = 1;
  return true;
}

void setup() {
  Serial.begin(921600);
  BLEDevice::init("");

  pBLEScan = BLEDevice::getScan();  // create new scan
  pBLEScan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks());
  pBLEScan->setActiveScan(true);  // active scan uses more power, but get results faster
  pBLEScan->setInterval(100);
  pBLEScan->setWindow(99);    // less or equal setInterval value

}

void loop() {
  drainSerialRing();

  if (deviceMac.isEmpty()) {
    pBLEScan->clearResults();  // delete results fromBLEScan buffer to release memory
    pBLEScan->start(scanTime, false);
  } else {
    if (isConnected == 0) {
      connectToServer();
      delay(1000);
    }
  }
}

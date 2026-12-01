#include <BLEDevice.h>
#include <BLEUtils.h>
#include <BLEScan.h>
#include <BLEUUID.h>
#include <BLEAdvertisedDevice.h>

//BLE服务器UUID
static BLEUUID serviceUUID("6E40000B-B5A3-F393-E0A9-E50E24DCCA9E");
static BLEUUID charUUID("6E40000C-B5A3-F393-E0A9-E50E24DCCA9E");
BLERemoteCharacteristic* pRemoteCharacteristic;
BLEClient* pClient;
bool isConnected = 0;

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
    pClient->setMTU(500);
    isConnected = 1;
  };

  void onDisconnect(BLEClient* pclient) {
    isConnected = 0;
  }
};
// 收到服务推送的数据时的回调函数
void NotifyCallback(BLERemoteCharacteristic* pBLERemoteCharacteristic, uint8_t* pData, size_t length, bool isNotify) {
  Serial.write(pData, length);
}

bool connectToServer() {

  Serial.print("Forming a connection to ");
  pClient = BLEDevice::createClient();
  pClient->setClientCallbacks(new MyClientCallback());
  // 连接到BLE服务
  pClient->connect(BLEAddress(deviceMac));  
  // 替换为BLE从机的地址

  BLERemoteService* pRemoteService = pClient->getService(serviceUUID);
  if (pRemoteService == nullptr) {
    Serial.print("Failed to find our service UUID: ");
    pClient->disconnect();
    return false;
  }

  pRemoteCharacteristic = pRemoteService->getCharacteristic(charUUID);
  if (pRemoteCharacteristic == nullptr) {
    Serial.print("Failed to find our characteristic UUID");
    pClient->disconnect();
    return false;
  }

  // 读取和写入特性
  pRemoteCharacteristic->writeValue("Hello World");
  String value = pRemoteCharacteristic->readValue();
  Serial.print("The characteristic value was: ");
  Serial.println(value.c_str());

  if (pRemoteCharacteristic->canNotify()) {  // 如果特征值启用了推送则添加推送接收处理
    pRemoteCharacteristic->registerForNotify(NotifyCallback);
  }
  return true;
}

void setup() {
  Serial.begin(921600);
  Serial.println("Starting Arduino BLE Client application...");
  BLEDevice::init("");

  pBLEScan = BLEDevice::getScan();  // create new scan
  pBLEScan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks());
  pBLEScan->setActiveScan(true);  // active scan uses more power, but get results faster
  pBLEScan->setInterval(100);
  pBLEScan->setWindow(99);    // less or equal setInterval value

}

void loop() {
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

// RC11: declared human/bench experiment; boot OFF; broadcast writes and head-only readback.
#include <Arduino.h>
#include <WiFi.h>
#include <SPI.h>
#include <sys/socket.h>
#include <errno.h>
#include <esp_timer.h>
#include <esp_system.h>
#include <esp_random.h>
#include <esp_heap_caps.h>
#include <esp_wifi.h>
#include "send_policy.h"
#include "rld_control_state.h"
#include <driver/gpio.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include "LH001_99.h"
#include "config.h"
#include "diagnostic_core.h"
#include "scan_timing.h"
#include "timing_control.h"

static_assert(EEG_TARGET_HZ>=10 && EEG_TARGET_HZ<=250,"Target must be 10..250 Hz");
static_assert(EEG_PGA_GAIN==12 || EEG_PGA_GAIN==24,"Use 12 or 24 gain");
static_assert(EEG_MUX_SETTLE_US<=5000,"Settle must be <=5000 us");
static_assert(EEG_DISCARD_FIRST==0 || EEG_DISCARD_FIRST==1,"Discard must be 0/1");
static const uint32_t PERIOD_US=1000000UL/EEG_TARGET_HZ;
static const uint8_t GAIN_REG=EEG_PGA_GAIN==24?ENUM_LH001_99_PGA_PGAGAIN_24:ENUM_LH001_99_PGA_PGAGAIN_12;
WiFiServer legacyServer(9000),diagServer(9001),httpServer(80);
TaskHandle_t acqHandle=nullptr;
portMUX_TYPE stateMux=portMUX_INITIALIZER_UNLOCKED;
portMUX_TYPE edgeMux=portMUX_INITIALIZER_UNLOCKED;
volatile uint32_t edgeCount=0,lastEdgeUs=0;
static bool configOk=false,taskOk=false;
static RldControlState rldControl;
static TimingControlState timingControl;
static volatile uint8_t acquisitionProfile=0;
static uint32_t controlClientToken=0,controlClientId=0;
static bool operatorHumanScene=false,operatorSceneKnown=false;
static const uint8_t auditAddr[]={ADDR_LH001_99_RLDCON,ADDR_LH001_99_PGAGAIN,
  ADDR_LH001_99_CONFIG1,ADDR_LH001_99_MODCLK,ADDR_LH001_99_SPICTRL,
  ADDR_LH001_99_BUFCON,ADDR_LH001_99_ADCCTRL,ADDR_LH001_99_PGACTRL,
  ADDR_LH001_99_PGACTRL1,ADDR_LH001_99_CLKCON,
  ADDR_LH001_99_LOCON1,ADDR_LH001_99_LOCON2,ADDR_LH001_99_LOCON3};
static uint8_t auditValue[sizeof(auditAddr)],auditSecond[sizeof(auditAddr)];
struct Diagnostics {
  uint32_t attempts=0,frames=0,overruns=0,timeouts=0,edgeErrors=0;
  uint32_t overflow=0,sent=0,tcpErrors=0,discardedDisconnected=0;
  uint32_t sendRetries=0,recoveredBatches=0,sendTimeouts=0,sendFatal=0;
  uint32_t peerCloses=0,ringHighWater=0,maxSendWaitMs=0;
  uint32_t apJoins=0,apLeaves=0,lastApEventMs=0,lastCloseMs=0,lastCloseReason=0;
  int32_t lastSendErrno=0;
  uint32_t lastScanUs=0,maxScanUs=0,lastIntervalUs=0,maxIntervalUs=0;
  uint32_t minConversionUs=0xffffffffU,maxConversionUs=0,maxReadUs=0,maxMuxUs=0;
  uint32_t maxWakeLatencyUs=0,conversionCount=0;
  uint64_t conversionSumUs=0,firstStartUs=0,lastStartUs=0;
  uint32_t nearTotal[16]={},exactTotal[16]={};
  uint32_t timingFrames=0,idleYields=0;
  uint64_t scanSumUs=0,muxSumUs=0,readSumUs=0,wakeSumUs=0,frameConversionSumUs=0,otherSumUs=0;
} stats;
// Acquisition-only scratch: published once per completed scan, not per slot.
struct FrameMetrics {
  uint32_t conversions=0,conversionUs=0,muxUs=0,readUs=0,wakeUs=0;
  uint32_t minConversionUs=0xffffffffU,maxConversionUs=0,maxMuxUs=0,maxReadUs=0,maxWakeUs=0;
} metrics;
static uint16_t RING_SIZE=0;
static EegFrame* ringBuf=nullptr;
static uint32_t sendTimeoutMs=EEG_SEND_FALLBACK_TIMEOUT_MS;
static uint32_t bootId=0;
static bool ringInPsram=false;
static bool allocateRing() {
  if(psramFound()) {
    RING_SIZE=4096;
    ringBuf=(EegFrame*)heap_caps_malloc(sizeof(EegFrame)*RING_SIZE,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT);
    ringInPsram=ringBuf!=nullptr;
  }
  if(!ringBuf) {
    RING_SIZE=1024;
    ringBuf=(EegFrame*)heap_caps_malloc(sizeof(EegFrame)*RING_SIZE,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT);
  }
  if(!ringBuf){RING_SIZE=0;return false;}
  sendTimeoutMs=ringInPsram?EEG_SEND_TIMEOUT_MS:EEG_SEND_FALLBACK_TIMEOUT_MS;
  return true;
}
static const char* resetName(esp_reset_reason_t r) {
  switch(r) {
    case ESP_RST_POWERON:return "POWER_ON";
    case ESP_RST_EXT:return "EXTERNAL_RESET";
    case ESP_RST_SW:return "SOFTWARE_RESET";
    case ESP_RST_PANIC:return "PANIC";
    case ESP_RST_INT_WDT:return "INTERRUPT_WATCHDOG";
    case ESP_RST_TASK_WDT:return "TASK_WATCHDOG";
    case ESP_RST_WDT:return "WATCHDOG";
    case ESP_RST_BROWNOUT:return "BROWNOUT";
    case ESP_RST_DEEPSLEEP:return "DEEP_SLEEP";
    default:return "OTHER";
  }
}
static void apEvent(WiFiEvent_t event) {
  if(event!=ARDUINO_EVENT_WIFI_AP_STACONNECTED && event!=ARDUINO_EVENT_WIFI_AP_STADISCONNECTED)return;
  portENTER_CRITICAL(&stateMux);
  if(event==ARDUINO_EVENT_WIFI_AP_STACONNECTED)stats.apJoins++;else stats.apLeaves++;
  stats.lastApEventMs=millis();
  portEXIT_CRITICAL(&stateMux);
}
static uint16_t wr=0,rd=0;

void ARDUINO_ISR_ATTR drdyISR() {
  portENTER_CRITICAL_ISR(&edgeMux);
  lastEdgeUs=micros();edgeCount++;
  portEXIT_CRITICAL_ISR(&edgeMux);
  if(acquisitionProfile==2) {
    BaseType_t wake=pdFALSE;
    if(acqHandle)xTaskNotifyFromISR(acqHandle,1,eSetBits,&wake);
    if(wake)portYIELD_FROM_ISR();
  }
}
void snapshotEdge(uint32_t& n,uint32_t& us) {
  portENTER_CRITICAL(&edgeMux);n=edgeCount;us=lastEdgeUs;portEXIT_CRITICAL(&edgeMux);
}
// Only acquisition owns SPI. One Arduino bus transaction per scan; separate CS windows for RDATA and WREG.
void selectMux(uint8_t channel, bool waitSettle=true) {
  gpio_set_level((gpio_num_t)SPI_SS,0);delayMicroseconds(EEG_CS_SETUP_US);
  SPI.transfer(SPI_CMD_WREG_MSK|ADDR_LH001_99_ADCCHCON);delayMicroseconds(EEG_CMD_GAP_US);
  SPI.transfer(0);delayMicroseconds(EEG_CMD_GAP_US);
  SPI.transfer(EEG_TEST_PATTERN ? (0xf0 | ((channel&1)?0x0d:0x0b)) : ((ENUM_LH001_99_ADCCHN_RLDIN<<4)|(channel&15)));
  delayMicroseconds(EEG_CS_HOLD_US);gpio_set_level((gpio_num_t)SPI_SS,1);
  delayMicroseconds(EEG_CS_HIGH_US);
  if(waitSettle && EEG_MUX_SETTLE_US)delayMicroseconds(EEG_MUX_SETTLE_US);
}
void readPair(int32_t& a,int32_t& b) {
  uint8_t tx[7]={SPI_CMD_RDATA,0,0,0,0,0,0},rx[7]={};
  gpio_set_level((gpio_num_t)SPI_SS,0);delayMicroseconds(EEG_CS_SETUP_US);
  SPI.transferBytes(tx,rx,7);
  delayMicroseconds(EEG_CS_HOLD_US);gpio_set_level((gpio_num_t)SPI_SS,1);
  delayMicroseconds(EEG_CS_HIGH_US);
  a=eegSign24(((uint32_t)rx[1]<<16)|((uint32_t)rx[2]<<8)|rx[3]);
  b=eegSign24(((uint32_t)rx[4]<<16)|((uint32_t)rx[5]<<8)|rx[6]);
}
bool convertPair(int32_t& a,int32_t& b,uint32_t& readyUs,uint8_t nextChannel) {
  // Hold START low before the next conversion; discard any stale notification.
  gpio_set_level((gpio_num_t)START_PIN,0);delayMicroseconds(2);
  uint32_t before,ignored; snapshotEdge(before,ignored);
  if(acquisitionProfile==2){uint32_t stale=0;xTaskNotifyWait(0,0xffffffffU,&stale,0);}
  uint32_t started=micros();gpio_set_level((gpio_num_t)START_PIN,1);
  uint32_t count=before,edge=0;
  for(;;) {
    if(acquisitionProfile!=2) {
      if(edgeCount!=before){snapshotEdge(count,edge);if(count!=before)break;}
    } else {
      snapshotEdge(count,edge);if(count!=before)break;
    }
    if((uint32_t)(micros()-started)>=EEG_CONVERSION_TIMEOUT_US) {
      lh001_99_adc_stop();
      portENTER_CRITICAL(&stateMux);stats.timeouts++;portEXIT_CRITICAL(&stateMux);
      return false;
    }
    if(acquisitionProfile==2){uint32_t bits=0;xTaskNotifyWait(0,0xffffffffU,&bits,1);}
  }
  uint32_t conv=edge-started,wake=micros()-edge;
  // Stale/duplicate edges must not produce a labelled EEG frame.
  if(count-before!=1 || conv>EEG_CONVERSION_TIMEOUT_US || conv<20) {
    lh001_99_adc_stop();
    portENTER_CRITICAL(&stateMux);stats.edgeErrors++;portEXIT_CRITICAL(&stateMux);
    return false;
  }
  readyUs=edge;
  // Conversion is complete. Hold START low before WREG. The completed
  // output latch is read before the next START. This follows the prior V22
  // WREG-next/RDATA-current ordering; verify channel identity on the bench.
  gpio_set_level((gpio_num_t)START_PIN,0);
  uint32_t muxBegin=micros();
  selectMux(nextChannel,false);
  uint32_t muxTime=micros()-muxBegin;
  metrics.muxUs+=muxTime;if(muxTime>metrics.maxMuxUs)metrics.maxMuxUs=muxTime;
  uint32_t settledFrom=micros();
  uint32_t readStart=micros();readPair(a,b);uint32_t readTime=micros()-readStart;
  // Let analog MUX settling overlap the old conversion's SPI read.
  // The full requested 20 us is retained; ADC DRDY is never skipped.
  uint32_t already=micros()-settledFrom;
  if(already<EEG_MUX_SETTLE_US)delayMicroseconds(EEG_MUX_SETTLE_US-already);
  metrics.conversions++;metrics.conversionUs+=conv;metrics.readUs+=readTime;metrics.wakeUs+=wake;
  if(conv<metrics.minConversionUs)metrics.minConversionUs=conv;
  if(conv>metrics.maxConversionUs)metrics.maxConversionUs=conv;
  if(wake>metrics.maxWakeUs)metrics.maxWakeUs=wake;
  if(readTime>metrics.maxReadUs)metrics.maxReadUs=readTime;
  return true;
}
void initAfe() {
  LH001_99_Spi_Init();lh001_99_sw_reset();lh001_99_adc_stop();
  lh001_99_spi_daisy_mode(1);
  lh001_99_rld_init(EEG_RLD_BENCH_ENABLE,ENUM_LH001_99_RLD_REF_AVDD_DIV2,ENUM_LH001_99_RLD_CHOP_FMOD_DIV32);
  LH001_99_PGA_INIT_t p={};p.gain=GAIN_REG;p.pga_bypass=0;
  p.power_mode=ENUM_LH001_99_PGA_POWER_HP;p.comm_sense_en=1;
  p.pga_chop=ENUM_LH001_99_PGA_CHOP_DIV16;lh001_99_pga_init(&p);
  LH001_99_ADC_INIT_t a={};a.Fmodclk=ENUM_LH001_99_ADC_FMODCLK_512K;
  a.oversample_rate=ENUM_LH1299_ADC_DR_DIV64;a.conv_mode=ENUM_LH001_99_ADC_SINGLE;
  a.ref_sel=ENUM_LH001_99_ADC_REF_2V5;lh001_99_adc_init(&a);
  // Disable lead-off excitation. Retain all unrelated reset bits.
  uint8_t v;lh001_99_read_regs(ADDR_LH001_99_LOCON2,&v,1);
  v=(v & ~(MSK_LH001_99_LOCON2_ACLOEN|MSK_LH001_99_LOCON2_SINKEN|MSK_LH001_99_LOCON2_RLDLOEN))|MSK_LH001_99_LOCON2_SOURCEENB;
  lh001_99_write_regs(ADDR_LH001_99_LOCON2,&v,1);
  lh001_99_read_regs(ADDR_LH001_99_LOCON3,&v,1);
  v&=~MSK_LH001_99_LOCON3_DCLOEN;lh001_99_write_regs(ADDR_LH001_99_LOCON3,&v,1);
  delay(50);
  configOk=true;
  for(size_t i=0;i<sizeof(auditAddr);i++) {
    lh001_99_read_regs(auditAddr[i],auditValue+i,1);
    lh001_99_read_regs(auditAddr[i],auditSecond+i,1);
    configOk=configOk&&(auditValue[i]==auditSecond[i]);
  }
  configOk=configOk&&((auditValue[0]&15)==(EEG_RLD_BENCH_ENABLE?5:1))&&(auditValue[1]==GAIN_REG)
    &&((auditValue[2]&15)==14)&&(auditValue[3]==4)
    &&((auditValue[4]&7)==5)&&((auditValue[5]&0x34)==0x34)
    &&((auditValue[11]&0x3f)==0x18)&&((auditValue[12]&7)==0);
}
void serviceRldControl() {
  RldWork work;bool pending;
  portENTER_CRITICAL(&stateMux);
  rldControl.expire(esp_timer_get_time());pending=rldControl.pending();work=rldControl.work();
  portEXIT_CRITICAL(&stateMux);
  if(!pending)return;
  SPI.beginTransaction(SPISettings(EEG_REG_SPI_HZ,MSBFIRST,SPI_MODE1));
  // Never stop/reconfigure mid-conversion. This function runs between full scans.
  if(work.write) {
    lh001_99_adc_stop();
    lh001_99_rld_init(work.on?1:0,ENUM_LH001_99_RLD_REF_AVDD_DIV2,ENUM_LH001_99_RLD_CHOP_FMOD_DIV32);
  }
  uint8_t value=0;lh001_99_read_regs(ADDR_LH001_99_RLDCON,&value,1);
  bool ok=(value&15)==(work.on?5:1);
  if(!ok) {
    lh001_99_adc_stop();
    lh001_99_rld_init(0,ENUM_LH001_99_RLD_REF_AVDD_DIV2,ENUM_LH001_99_RLD_CHOP_FMOD_DIV32);
    lh001_99_read_regs(ADDR_LH001_99_RLDCON,&value,1);
  }
  SPI.endTransaction();
  portENTER_CRITICAL(&stateMux);
  rldControl.complete(work,value,ok,esp_timer_get_time());
  portEXIT_CRITICAL(&stateMux);
}
uint32_t requestRld(bool on,uint32_t seconds,uint32_t token=0,bool human=false) {
  portENTER_CRITICAL(&stateMux);
  uint32_t id=(!on||(configOk&&taskOk&&!timingControl.pending()))?rldControl.set(on,seconds,esp_timer_get_time()):0;
  if(id){controlClientToken=token;controlClientId=id;if(on){operatorHumanScene=human;operatorSceneKnown=true;}}
  portEXIT_CRITICAL(&stateMux);return id;
}
uint32_t requestRldRead(uint32_t token=0) {
  portENTER_CRITICAL(&stateMux);uint32_t id=taskOk?rldControl.read():0;
  if(id){controlClientToken=token;controlClientId=id;}
  portEXIT_CRITICAL(&stateMux);return id;
}
uint32_t requestTiming(uint8_t profile,uint32_t token) {
  portENTER_CRITICAL(&stateMux);
  bool allowed=configOk&&taskOk&&!rldControl.active&&!rldControl.requestedOn&&!rldControl.pending()&&!rldControl.fault;
  uint32_t id=timingControl.request(profile,token,allowed);
  portEXIT_CRITICAL(&stateMux);return id;
}
void serviceTimingControl() {
  portENTER_CRITICAL(&stateMux);
  if(timingControl.pending()) {
    timingControl.apply(esp_timer_get_time());acquisitionProfile=timingControl.profile;
  }
  portEXIT_CRITICAL(&stateMux);
}
void waitUntil(uint64_t target) {
  for(;;) {
    int64_t left=(int64_t)(target-(uint64_t)esp_timer_get_time());
    if(left<=0)return;
    if(left>2000)vTaskDelay(1);else delayMicroseconds((uint32_t)left);
  }
}
void acquisitionTask(void*) {
  uint64_t due=esp_timer_get_time(),previous=0;uint32_t sequence=0;
  bool priorFailed=false,muxPrepared=false,afterYield=false;
  for(;;) {
    waitUntil(due);serviceRldControl();serviceTimingControl();EegFrame f={};f.seq=sequence++;f.startUs=esp_timer_get_time();
    f.flags|=(uint32_t)acquisitionProfile<<8;
    if(afterYield)f.flags|=1024;
    afterYield=false;
    portENTER_CRITICAL(&stateMux);
    if(rldControl.active)f.flags|=16;
    if(rldControl.fault)f.flags|=32;
    portEXIT_CRITICAL(&stateMux);
    if(EEG_REVERSE_SCAN)f.flags|=2;
    if(EEG_DISCARD_FIRST)f.flags|=4;
    if(priorFailed)f.flags|=8;
    portENTER_CRITICAL(&stateMux);
    stats.attempts++;
    if(previous){stats.lastIntervalUs=f.startUs-previous;if(stats.lastIntervalUs>stats.maxIntervalUs)stats.maxIntervalUs=stats.lastIntervalUs;}
    if(!stats.firstStartUs)stats.firstStartUs=f.startUs;
    stats.lastStartUs=f.startUs;
    portEXIT_CRITICAL(&stateMux);
    previous=f.startUs;bool ok=true;metrics=FrameMetrics{};
    SPI.beginTransaction(SPISettings(EEG_SPI_HZ,MSBFIRST,SPI_MODE1));
    if(!muxPrepared)selectMux(EEG_REVERSE_SCAN?7:0);
    for(int slot=0;slot<8;slot++) {
      uint8_t ch=EEG_REVERSE_SCAN?(7-slot):slot;
      uint8_t nextCh=EEG_REVERSE_SCAN?((ch+7)%8):((ch+1)%8);
      int32_t a,b;uint32_t ready=0;
      if(EEG_DISCARD_FIRST && !convertPair(a,b,ready,ch)){ok=false;break;}
      if(!convertPair(a,b,ready,nextCh)){ok=false;break;}
      f.code[ch]=a;f.code[ch+8]=b;
      f.offsetUs[ch]=(uint32_t)(ready-(uint32_t)f.startUs);
    }
    SPI.endTransaction(); // Also reached on conversion failure; never leak the bus lock.
    f.endUs=esp_timer_get_time();uint32_t elapsed=f.endUs-f.startUs;
    if(elapsed>PERIOD_US)f.flags|=1;
    priorFailed=!ok;muxPrepared=ok;
    portENTER_CRITICAL(&stateMux);
    stats.conversionCount+=metrics.conversions;stats.conversionSumUs+=metrics.conversionUs;
    if(metrics.minConversionUs<stats.minConversionUs)stats.minConversionUs=metrics.minConversionUs;
    if(metrics.maxConversionUs>stats.maxConversionUs)stats.maxConversionUs=metrics.maxConversionUs;
    if(metrics.maxReadUs>stats.maxReadUs)stats.maxReadUs=metrics.maxReadUs;
    if(metrics.maxMuxUs>stats.maxMuxUs)stats.maxMuxUs=metrics.maxMuxUs;
    if(metrics.maxWakeUs>stats.maxWakeLatencyUs)stats.maxWakeLatencyUs=metrics.maxWakeUs;
    stats.lastScanUs=elapsed;if(elapsed>stats.maxScanUs)stats.maxScanUs=elapsed;
    if(elapsed>PERIOD_US)stats.overruns++;
    if(ok) {
      stats.frames++;stats.timingFrames++;
      stats.scanSumUs+=elapsed;stats.muxSumUs+=metrics.muxUs;stats.readSumUs+=metrics.readUs;
      stats.wakeSumUs+=metrics.wakeUs;stats.frameConversionSumUs+=metrics.conversionUs;
      uint32_t accounted=metrics.muxUs+metrics.readUs+metrics.wakeUs+metrics.conversionUs;
      stats.otherSumUs+=elapsed>accounted?elapsed-accounted:0;
      for(int ch=0;ch<16;ch++) {
        int32_t v=f.code[ch];
        if(v>=7969177 || v<=-7969177){stats.nearTotal[ch]++;f.rails|=1U<<ch;}
        if(v==8388607 || v==-8388608)stats.exactTotal[ch]++;
      }
      uint16_t next=(wr+1)%RING_SIZE;
      if(next!=rd){
        ringBuf[wr]=f;wr=next;
        uint32_t count=RING_SIZE?(wr+RING_SIZE-rd)%RING_SIZE:0;
        if(count>stats.ringHighWater)stats.ringHighWater=count;
      }else stats.overflow++;
    }
    portEXIT_CRITICAL(&stateMux);
    if(!ok) {lh001_99_adc_stop();vTaskDelay(2);}
    // Explicit diagnostic intervention. Same ADC settings in all profiles.
    // Keep idle/watchdog service. Notification mode blocks on each conversion.
    uint16_t cadence=acquisitionProfile==0?128:acquisitionProfile==1?64:0;
    if(cadence && sequence%cadence==0){
      vTaskDelay(1);afterYield=true;
      portENTER_CRITICAL(&stateMux);stats.idleYields++;portEXIT_CRITICAL(&stateMux);
    }
    due=eegNextStart(f.startUs,PERIOD_US,esp_timer_get_time());
  }
}
String statusJson() {
  Diagnostics d;uint16_t count;
  portENTER_CRITICAL(&stateMux);d=stats;count=RING_SIZE?(wr+RING_SIZE-rd)%RING_SIZE:0;portEXIT_CRITICAL(&stateMux);
  String s;s.reserve(6000);s="{\"fw_id\":\"EEG_LH001_V24_CAPTURE\",\"fw_revision\":\"20261108_RC12_TIMING_DIAG_V1\",";
  s+="\"send_timeout_ms\":"+String(sendTimeoutMs)+",";
  s+="\"startup_config_ok\":"+String(configOk?"true":"false")+",";
  s+="\"acquisition_enabled\":"+String(taskOk?"true":"false")+",";
  s+="\"human_use_allowed\":false,\"hardware_safety_verified\":false,\"rld_per_chip_verified\":false,";
  RldControlState r;uint32_t token,clientId;bool human,sceneKnown;
  portENTER_CRITICAL(&stateMux);r=rldControl;token=controlClientToken;clientId=controlClientId;human=operatorHumanScene;sceneKnown=operatorSceneKnown;portEXIT_CRITICAL(&stateMux);
  s+="\"control_client_token_supported\":true,\"control_client_token\":"+String(token)+",";
  s+="\"control_client_request_id\":"+String(clientId)+",";
  s+="\"physical_scene_detected\":false,\"rld_operator_scene\":\""+String(sceneKnown?(human?"HUMAN_VALIDATION":"DEVICE_BENCH"):"UNSPECIFIED")+"\",";
  s+="\"human_rld_joint_validation_supported\":true,\"ordinary_tasks_require_rld_off\":true,";
  bool rldRestricted=r.active||r.requestedOn||r.pending()||r.fault||EEG_TEST_PATTERN;
  s+="\"human_validation_recording_supported\":"+String(rldRestricted?"false":"true")+",";
  s+="\"bench_only\":"+String((EEG_TEST_PATTERN||((r.active||r.requestedOn)&&!human))?"true":"false")+",";
  s+="\"rld_drive_enabled\":"+String(r.active?"true":"false")+",";
  s+="\"rld_requested_on\":"+String(r.requestedOn?"true":"false")+",";
  s+="\"rld_fault\":"+String(r.fault?"true":"false")+",";
  s+="\"rld_scope\":\"broadcast_to_both_chips_chain_head_readback_only\",\"timing_candidate\":true,";
  s+="\"rld_control_protocol\":\"RLD_CONTROL_V1\",\"rld_control_bench_only\":false,";
  s+="\"control_requested_id\":"+String(r.requestedId)+",\"control_applied_id\":"+String(r.appliedId)+",";
  s+="\"rld_head_readback\":"+String(r.head)+",\"rld_readback_ok\":"+String(r.fault?"false":"true")+",";
  s+="\"rld_applied_at_us\":"+String((unsigned long long)r.appliedAtUs)+",";
  s+="\"rld_read_at_us\":"+String((unsigned long long)r.readAtUs)+",";
  s+="\"rld_deadline_us\":"+String((unsigned long long)r.deadlineUs)+",";
  s+="\"rld_max_on_seconds\":180,\"auto_off_count\":"+String(r.autoOffCount)+",";
  s+="\"test_pattern\":"+String(EEG_TEST_PATTERN)+",";
  s+="\"register_scope\":\"chain_head_only\",\"registers_are_startup_snapshot\":true,\"sample_rate\":"+String(EEG_TARGET_HZ)+",";
  s+="\"ring_capacity_frames\":"+String(RING_SIZE?RING_SIZE-1:0)+",";
  s+="\"ring_in_psram\":"+String(ringInPsram?"true":"false")+",";
  s+="\"boot_id\":"+String(bootId)+",";
  s+="\"reset_reason_code\":"+String((int)esp_reset_reason())+",";
  s+="\"reset_reason\":\""+String(resetName(esp_reset_reason()))+"\",";
  s+="\"free_internal_heap\":"+String(heap_caps_get_free_size(MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT))+",";
  s+="\"minimum_free_heap\":"+String(esp_get_minimum_free_heap_size())+",";
  s+="\"ap_station_count\":"+String(WiFi.softAPgetStationNum())+",";
  s+="\"ap_channel\":"+String(EEG_AP_CHANNEL)+",";
  s+="\"target_hz\":"+String(EEG_TARGET_HZ)+",\"afe_pga_gain\":"+String(EEG_PGA_GAIN)+",";
  s+="\"mux_settle_us\":"+String(EEG_MUX_SETTLE_US)+",\"reverse_scan\":"+String(EEG_REVERSE_SCAN)+",";
  s+="\"discard_first\":"+String(EEG_DISCARD_FIRST)+",\"spi_hz\":"+String(EEG_SPI_HZ)+",";
  s+="\"register_spi_hz\":"+String(EEG_REG_SPI_HZ)+",";
  s+="\"acquisition_task_priority\":"+String(EEG_ACQ_PRIORITY)+",";
  s+="\"spi_cmd_gap_us\":"+String(EEG_CMD_GAP_US)+",\"spi_cs_hold_us\":"+String(EEG_CS_HOLD_US)+",";
  s+="\"expected_frame_period_us\":"+String(PERIOD_US)+",";
  s+="\"rate_scheduling\":\"no_burst_catchup_no_interpolation\",";
  s+="\"config1_dr\":6,\"modclk_divider\":4,\"single_shot\":true,";
  s+="\"legacy_port\":9000,\"diagnostic_port\":9001,\"diagnostic_frame_bytes\":132,";
  s+="\"uptime_us\":"+String((unsigned long long)esp_timer_get_time())+",";
  #define FIELD(k,v) s+="\"" k "\":"+String(v)+",";
  TimingControlState tc;
  portENTER_CRITICAL(&stateMux);tc=timingControl;portEXIT_CRITICAL(&stateMux);
  FIELD("drdy_polling",tc.profile!=2?1:0) FIELD("idle_yield_count",d.idleYields)
  FIELD("timing_control_version",1) FIELD("timing_profile",tc.profile)
  FIELD("timing_requested_profile",tc.requestedProfile)
  FIELD("timing_yield_every",tc.yieldEvery())
  FIELD("timing_requested_id",tc.requestedId) FIELD("timing_applied_id",tc.appliedId)
  FIELD("timing_client_token",tc.clientToken)
  FIELD("timing_applied_at_us",(unsigned long long)tc.appliedAtUs)
  FIELD("scan_attempts",d.attempts) FIELD("complete_frames",d.frames)
  FIELD("deadline_misses",d.overruns) FIELD("scan_timeouts",d.timeouts)
  FIELD("edge_errors",d.edgeErrors) FIELD("ring_overflow",d.overflow)
  FIELD("net_frames_sent",d.sent) FIELD("tcp_errors",d.tcpErrors)
  FIELD("send_retry_count",d.sendRetries) FIELD("send_recovered_batches",d.recoveredBatches)
  FIELD("send_timeout_count",d.sendTimeouts) FIELD("send_fatal_count",d.sendFatal)
  FIELD("last_send_errno",d.lastSendErrno) FIELD("peer_close_count",d.peerCloses)
  FIELD("ring_high_water",d.ringHighWater) FIELD("max_send_wait_ms",d.maxSendWaitMs)
  FIELD("ap_station_join_count",d.apJoins) FIELD("ap_station_leave_count",d.apLeaves)
  FIELD("last_ap_event_ms",d.lastApEventMs)
  FIELD("last_tcp_close_ms",d.lastCloseMs) FIELD("last_tcp_close_reason",d.lastCloseReason)
  FIELD("discarded_disconnected",d.discardedDisconnected) FIELD("ring_count",count)
  FIELD("last_scan_us",d.lastScanUs) FIELD("max_scan_us",d.maxScanUs)
  FIELD("last_start_interval_us",d.lastIntervalUs) FIELD("max_start_interval_us",d.maxIntervalUs)
  FIELD("min_conversion_us",d.conversionCount?d.minConversionUs:0)
  FIELD("max_conversion_us",d.maxConversionUs)
  FIELD("mean_conversion_us",d.conversionCount?(double)d.conversionSumUs/d.conversionCount:0)
  FIELD("max_wake_latency_us",d.maxWakeLatencyUs) FIELD("max_read_us",d.maxReadUs) FIELD("max_mux_us",d.maxMuxUs)
  FIELD("timing_complete_frames",d.timingFrames)
  FIELD("timing_scan_sum_us",(unsigned long long)d.scanSumUs)
  FIELD("timing_conversion_sum_us",(unsigned long long)d.frameConversionSumUs)
  FIELD("timing_mux_sum_us",(unsigned long long)d.muxSumUs)
  FIELD("timing_read_sum_us",(unsigned long long)d.readSumUs)
  FIELD("timing_wake_sum_us",(unsigned long long)d.wakeSumUs)
  FIELD("timing_other_sum_us",(unsigned long long)d.otherSumUs)
  FIELD("mean_scan_us",d.timingFrames?(double)d.scanSumUs/d.timingFrames:0)
  FIELD("mean_frame_conversion_us",d.timingFrames?(double)d.frameConversionSumUs/d.timingFrames:0)
  FIELD("mean_frame_mux_us",d.timingFrames?(double)d.muxSumUs/d.timingFrames:0)
  FIELD("mean_frame_read_us",d.timingFrames?(double)d.readSumUs/d.timingFrames:0)
  FIELD("mean_frame_wake_us",d.timingFrames?(double)d.wakeSumUs/d.timingFrames:0)
  FIELD("mean_frame_other_us",d.timingFrames?(double)d.otherSumUs/d.timingFrames:0)
  #undef FIELD
  s+="\"registers\":[";
  for(size_t i=0;i<sizeof(auditAddr);i++) {
    if(i){s+=',';}
    s+="{\"addr\":"+String(auditAddr[i])+",\"first\":"+String(auditValue[i])+",\"second\":"+String(auditSecond[i])+"}";
  }
  s+="],\"qc_near_rail_total\":[";
  for(int i=0;i<16;i++){if(i)s+=',';s+=String(d.nearTotal[i]);}
  s+="],\"qc_exact_rail_total\":[";
  for(int i=0;i<16;i++){if(i)s+=',';s+=String(d.exactTotal[i]);}
  s+="]}";return s;
}
void replyControl(WiFiClient& c,int code,const String& body) {
  c.print(code==200?"HTTP/1.1 200 OK\r\n":"HTTP/1.1 400 Bad Request\r\n");
  c.print("Content-Type: application/json; charset=utf-8\r\nCache-Control: no-store\r\nConnection: close\r\nContent-Length: ");
  c.print(body.length());c.print("\r\n\r\n");c.print(body);c.stop();
}
void serveHttp(WiFiClient c) {
  uint32_t start=millis();String request;
  while(c.connected()&&millis()-start<500) {
    while(c.available()) {
      request+=(char)c.read();
      if(request.length()>1024){c.stop();return;}
      if(request.endsWith("\r\n\r\n")) {
        String line=request.substring(0,request.indexOf("\r\n"));
        if(line=="GET / HTTP/1.1"||line=="GET /status HTTP/1.1") {replyControl(c,200,statusJson());return;}
        // Optional bounded token reconciles a lost HTTP reply. It does not
        // trigger retries or extend the absolute RLD ON deadline.
        uint32_t token=0;
        int tokenAt=line.indexOf("client_token=");
        if(tokenAt>=0){
          String number=line.substring(tokenAt+13,line.length()-9);
          bool valid=number.length()>0&&number.length()<=10;
          for(unsigned int i=0;i<number.length();i++)valid=valid&&isDigit(number[i]);
          unsigned long long value=strtoull(number.c_str(),nullptr,10);
          if(!valid||value==0||value>2147483647ULL){replyControl(c,400,"{\"error\":\"invalid_client_token\"}");return;}
          token=(uint32_t)value;
          line=line.substring(0,tokenAt-1)+" HTTP/1.1";
        }
        uint32_t id=0;
        const String timingPrefix="POST /timing/profile?value=";
        if(line.startsWith(timingPrefix)&&line.endsWith(" HTTP/1.1")) {
          String number=line.substring(timingPrefix.length(),line.length()-9);
          if(number.length()==1 && number[0]>='0' && number[0]<='2')id=requestTiming((uint8_t)(number[0]-'0'),token);
          if(id)replyControl(c,200,"{\"request_id\":"+String(id)+"}");
          else replyControl(c,400,"{\"error\":\"timing_requires_RLD_off_and_idle_control\"}");
          return;
        }
        if(line=="POST /rld/off HTTP/1.1")id=requestRld(false,0,token);
        else if(line=="POST /rld/readback HTTP/1.1")id=requestRldRead(token);
        else {
          String prefix="POST /rld/on?isolated=1&seconds=";
          // Separate explicitly acknowledged validation route; never mislabel human as isolated.
          const String humanPrefix="POST /rld/on?human_ack=1&hardware_ack=1&seconds=";
          if(line.startsWith(humanPrefix))prefix=humanPrefix;
          if(line.startsWith(prefix)&&line.endsWith(" HTTP/1.1")) {
            String number=line.substring(prefix.length(),line.length()-9);
            bool valid=number.length()>0&&number.length()<=3;
            for(unsigned int i=0;i<number.length();i++)valid=valid&&isDigit(number[i]);
            uint32_t seconds=number.toInt();
            if(valid&&seconds>=1&&seconds<=180)id=requestRld(true,seconds,token,prefix==humanPrefix);
          }
        }
        if(id)replyControl(c,200,"{\"request_id\":"+String(id)+"}");
        else replyControl(c,400,"{\"error\":\"unsupported_request_busy_or_fault\"}");
        return;
      }
    }
    vTaskDelay(1);
  }
  c.stop();
}
// Close codes: 1 peer, 2 no-progress timeout, 3 fatal errno, 4 ring loss, 5 batch age.
void networkTask(void*) {
  WiFiClient c;bool diagnostic=false,hadClient=false;
  uint8_t bytes[132*8];uint32_t overflowBaseline=0;
  for(;;) {
    WiFiClient a=legacyServer.available();bool newDiag=false;
    if(!a){a=diagServer.available();newDiag=true;}
    if(a) {
      if(c&&c.connected())a.stop();
      else {
        c=a;diagnostic=newDiag;c.setNoDelay(true);hadClient=true;
        portENTER_CRITICAL(&stateMux);
        stats.discardedDisconnected+=(wr+RING_SIZE-rd)%RING_SIZE;rd=wr;
        overflowBaseline=stats.overflow;
        portEXIT_CRITICAL(&stateMux);
      }
    }
    if(!c||!c.connected()) {
      if(hadClient) {
        portENTER_CRITICAL(&stateMux);stats.peerCloses++;stats.lastCloseReason=1;stats.lastCloseMs=millis();portEXIT_CRITICAL(&stateMux);
        hadClient=false;
      }
      if(c)c.stop();
      portENTER_CRITICAL(&stateMux);stats.discardedDisconnected+=(wr+RING_SIZE-rd)%RING_SIZE;rd=wr;portEXIT_CRITICAL(&stateMux);
      vTaskDelay(1);continue;
    }
    size_t size=0;uint32_t batch=0;
    while(batch<8) {
      EegFrame f;bool have=false;
      portENTER_CRITICAL(&stateMux);
      if(rd!=wr){f=ringBuf[rd];rd=(rd+1)%RING_SIZE;have=true;}
      portEXIT_CRITICAL(&stateMux);
      if(!have)break;
      if(diagnostic)eegPack132(f,bytes+size);else eegPack52(f,bytes+size);
      size+=diagnostic?132:52;batch++;
    }
    if(!batch){vTaskDelay(1);continue;}
    EegSendProgress progress(size,millis(),sendTimeoutMs);
    uint32_t retries=0,closeReason=0;int lastError=0;
    while(!progress.done()) {
      uint32_t lost;
      portENTER_CRITICAL(&stateMux);lost=stats.overflow;portEXIT_CRITICAL(&stateMux);
      if(lost!=overflowBaseline){closeReason=4;break;}
      if(!c.connected()){closeReason=1;break;}
      closeReason=progress.expired(millis());if(closeReason)break;
      int n=::send(c.fd(),bytes+progress.written,size-progress.written,MSG_DONTWAIT);
      const int err=n<0?errno:0;
      if(n>0)progress.advance((size_t)n,millis());
      else if(n<0 && !eegRetryableSendError(err)){lastError=err;closeReason=3;break;}
      else {lastError=err;retries++;vTaskDelay(1);}
    }
    uint32_t elapsed=millis()-progress.started;
    portENTER_CRITICAL(&stateMux);
    stats.sent+=progress.written/(diagnostic?132:52);stats.sendRetries+=retries;
    if(elapsed>stats.maxSendWaitMs)stats.maxSendWaitMs=elapsed;
    if(progress.done() && retries)stats.recoveredBatches++;
    if(!progress.done()) {
      stats.tcpErrors++;stats.lastSendErrno=lastError;stats.lastCloseReason=closeReason;stats.lastCloseMs=millis();
      if(closeReason==2 || closeReason==5)stats.sendTimeouts++;
      if(closeReason==3)stats.sendFatal++;
      if(closeReason==1)stats.peerCloses++;
    }
    portEXIT_CRITICAL(&stateMux);
    if(!progress.done()){c.stop();hadClient=false;}
    // Always yield, including during recovery bursts. Never busy-loop the network task.
    vTaskDelay(1);
  }
}
void httpTask(void*) {
  for(;;){WiFiClient h=httpServer.available();if(h)serveHttp(h);vTaskDelay(1);}
}
void setup() {
  bootId=esp_random();setCpuFrequencyMhz(240);pinMode(DRDY_PIN,INPUT);initAfe();
  rldControl.head=auditValue[0];rldControl.active=(auditValue[0]&4)!=0;
  rldControl.readAtUs=rldControl.appliedAtUs=esp_timer_get_time();
  WiFi.onEvent(apEvent);WiFi.mode(WIFI_AP);WiFi.setSleep(false);
  WiFi.softAPConfig(IPAddress(192,168,4,1),IPAddress(192,168,4,1),IPAddress(255,255,255,0));
  WiFi.softAP("EEG_BENCH_RLD_AUDIT",nullptr,EEG_AP_CHANNEL);httpServer.begin();
  bool ringOk=allocateRing();
  if(!ringOk){configOk=false;lh001_99_adc_stop();}
  legacyServer.begin();diagServer.begin();
  if(ringOk && xTaskCreatePinnedToCore(networkTask,"EEG_NET",8192,nullptr,2,nullptr,0)!=pdPASS){lh001_99_adc_stop();return;}
  if(xTaskCreatePinnedToCore(httpTask,"EEG_HTTP",8192,nullptr,1,nullptr,0)!=pdPASS){lh001_99_adc_stop();return;}
  if(!configOk || !ringOk){lh001_99_adc_stop();return;}
  // Task waits for an initial notification so the ISR is attached before GO.
  auto starter=[](void*) {
    uint32_t bits;xTaskNotifyWait(0,0xffffffffU,&bits,portMAX_DELAY);
    acquisitionTask(nullptr);
  };
  taskOk=xTaskCreatePinnedToCore(starter,"EEG_ACQ",8192,nullptr,EEG_ACQ_PRIORITY,&acqHandle,1)==pdPASS;
  if(!taskOk){lh001_99_adc_stop();return;}
  attachInterrupt(digitalPinToInterrupt(DRDY_PIN),drdyISR,FALLING);
  xTaskNotify(acqHandle,2,eSetBits);
}
void loop(){delay(1000);}

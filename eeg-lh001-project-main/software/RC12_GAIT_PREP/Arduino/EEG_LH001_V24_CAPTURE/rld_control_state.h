#pragma once
#include <stdint.h>

// Pure control state; callers hold stateMux. SPI stays on acquisition core.
struct RldWork { uint32_t id=0;bool write=false,on=false; };
struct RldControlState {
  bool requestedOn=false,active=false,fault=false,pendingWrite=false;
  uint32_t requestedId=0,appliedId=0,autoOffCount=0;
  uint64_t deadlineUs=0,appliedAtUs=0,readAtUs=0;
  uint8_t head=1;
  bool pending() const {return requestedId!=appliedId;}
  uint32_t set(bool on,uint32_t seconds,uint64_t now) {
    if(on && (fault||pending()||seconds<1||seconds>180))return 0;
    uint64_t deadline=now+(uint64_t)seconds*1000000ULL;
    // ON again cannot extend a continuous ON interval.
    if(on&&requestedOn&&deadlineUs&&deadlineUs<deadline)deadline=deadlineUs;
    requestedOn=on;deadlineUs=on?deadline:0;pendingWrite=true;
    return ++requestedId;
  }
  uint32_t read() {
    if(pending())return 0;
    pendingWrite=false;return ++requestedId;
  }
  void expire(uint64_t now) {
    if(requestedOn&&deadlineUs&&now>=deadlineUs) {
      requestedOn=false;deadlineUs=0;pendingWrite=true;requestedId++;autoOffCount++;
    }
  }
  RldWork work() const {RldWork w;w.id=requestedId;w.write=pendingWrite;w.on=requestedOn;return w;}
  void complete(const RldWork& w,uint8_t value,bool ok,uint64_t now) {
    head=value;active=(value&4)!=0;readAtUs=now;appliedId=w.id;
    if(w.write)appliedAtUs=now;
    if(!ok) {
      fault=true;requestedOn=false;deadlineUs=0;
      // SPI caller already attempted OFF and read back its result.
    }
  }
};

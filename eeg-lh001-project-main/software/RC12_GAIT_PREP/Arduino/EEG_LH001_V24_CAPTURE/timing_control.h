#pragma once
#include <stdint.h>
// All calls use stateMux. Changes are applied only between complete scans.
struct TimingControlState {
  uint8_t profile=0,requestedProfile=0;
  uint32_t requestedId=0,appliedId=0,clientToken=0;
  uint64_t appliedAtUs=0;
  bool pending() const {return requestedId!=appliedId;}
  uint32_t request(uint8_t value,uint32_t token,bool allowed) {
    if(value>2 || !token || !allowed)return 0;
    if(token==clientToken)return value==requestedProfile?requestedId:0;
    if(pending())return 0;
    requestedProfile=value;clientToken=token;
    if(++requestedId==0)++requestedId;
    return requestedId;
  }
  void apply(uint64_t now) {profile=requestedProfile;appliedId=requestedId;appliedAtUs=now;}
  uint16_t yieldEvery() const {return profile==0?128:profile==1?64:0;}
};

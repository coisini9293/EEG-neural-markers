#pragma once
#include <stdint.h>
#include <stddef.h>
#include <errno.h>
inline bool eegRetryableSendError(int e) {
  return e==EAGAIN || e==EWOULDBLOCK || e==EINTR || e==ENOBUFS || e==ENOMEM;
}
struct EegSendProgress {
  size_t written=0,total;
  uint32_t started,lastProgress,budget;
  EegSendProgress(size_t size,uint32_t now,uint32_t timeout):total(size),started(now),lastProgress(now),budget(timeout){}
  bool done()const{return written==total;}
  void advance(size_t n,uint32_t now){written+=n;lastProgress=now;}
  uint32_t expired(uint32_t now)const {
    if((uint32_t)(now-lastProgress)>=budget)return 2;
    if((uint32_t)(now-started)>=budget+1000U)return 5;
    return 0;
  }
};

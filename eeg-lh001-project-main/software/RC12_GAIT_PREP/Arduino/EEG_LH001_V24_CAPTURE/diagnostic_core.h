#pragma once
#include <stdint.h>
#include <stddef.h>
inline int32_t eegSign24(uint32_t v) {
  v &= 0xffffffU;
  return (v & 0x800000U) ? (int32_t)(v | 0xff000000U) : (int32_t)v;
}
inline uint32_t eegCrc32(const uint8_t* p, size_t n) {
  uint32_t crc=0xffffffffU;
  for(size_t i=0;i<n;i++) {
    crc^=p[i];
    for(int b=0;b<8;b++) crc=(crc>>1)^((crc&1)?0xedb88320U:0U);
  }
  return ~crc;
}
inline void eegPut32(uint8_t* p,uint32_t v) {
  for(int i=0;i<4;i++)p[i]=(uint8_t)(v>>(8*i));
}
inline void eegPut64(uint8_t* p,uint64_t v) {
  for(int i=0;i<8;i++)p[i]=(uint8_t)(v>>(8*i));
}
struct EegFrame {
  uint32_t seq;
  uint64_t startUs,endUs;
  uint32_t flags;
  uint16_t rails;
  uint32_t offsetUs[8]; // Physical MUX index, DRDY edge relative to frame start.
  int32_t code[16];
};
inline void eegPack132(const EegFrame& f,uint8_t* p) {
  p[0]='E';p[1]='G';p[2]='2';p[3]='3';
  eegPut32(p+4,f.seq);eegPut64(p+8,f.startUs);eegPut64(p+16,f.endUs);
  eegPut32(p+24,f.flags);p[28]=f.rails&255;p[29]=f.rails>>8;p[30]=p[31]=0;
  for(int i=0;i<8;i++)eegPut32(p+32+4*i,f.offsetUs[i]);
  for(int i=0;i<16;i++)eegPut32(p+64+4*i,(uint32_t)f.code[i]);
  eegPut32(p+128,eegCrc32(p,128));
}
inline void eegPack52(const EegFrame& f,uint8_t* p) {
  p[0]=0xab;p[1]=0xcd;
  for(int i=0;i<16;i++)for(int b=0;b<3;b++)p[2+3*i+b]=(uint32_t)f.code[i]>>(8*b);
  p[50]=0xdc;p[51]=0xba;
}
// No burst catch-up: each next start is at least one period after the last
// actual start. If conversion overruns, the next scan begins when available.
inline uint64_t eegNextStart(uint64_t lastStart,uint32_t period,uint64_t now) {
  uint64_t due=lastStart+period;return now>due?now:due;
}

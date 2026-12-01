#pragma once
// RC11 latency candidate: target250 / gain12 / settle20 / scan SPI8MHz.
// Actual per-channel rate must be measured from EG23 device timestamps.
// RLD ON requires the declared hardware context; software does not verify the physical wiring.
#define EEG_RLD_BENCH_ENABLE 0
#define EEG_TARGET_HZ 250
#define EEG_PGA_GAIN 12
#define EEG_MUX_SETTLE_US 20
#define EEG_REVERSE_SCAN 0
#define EEG_DISCARD_FIRST 0
#define EEG_CONVERSION_TIMEOUT_US 3000
#define EEG_SPI_HZ 8000000
#define EEG_REG_SPI_HZ 4000000
#define EEG_ACQ_PRIORITY (configMAX_PRIORITIES - 1)
// Existing V2.2 hardware pins and AP are preserved.
// Not a human-use clearance; no automatic RLD enabling or electrode injection.

// 1 = alternating internal-short / internal-test slots, isolated bench only.
#define EEG_TEST_PATTERN 0

// Bounded retry budgets are coordinated with the selected ring capacity.
// RC8: preserve partial writes; close only on fatal error or bounded stall.
// PSRAM ring: 4095 frames (~16.4 s at 250 Hz), stall budget 8 s.
// Internal fallback: 1023 frames (~4.1 s), stall budget 2.5 s.
#define EEG_SEND_TIMEOUT_MS 8000
#define EEG_SEND_FALLBACK_TIMEOUT_MS 2500
#define EEG_AP_CHANNEL 1

// Runtime ON is explicitly requested. Always boot OFF.
static_assert(EEG_RLD_BENCH_ENABLE==0,"Runtime-control firmware must boot with RLD OFF");

// RC12 runtime timing profiles: 0=poll/128, 1=poll/64, 2=notification.
// Gain, MUX settle, SPI and ADC conversion mode remain identical.

#pragma once
// LH001-99 manual pp20,30. CLK=2.048MHz: tSDECODE=4tCLK=1.953125us.
// At 8MHz, a command byte is1us; add1us between bytes (not bulk WREG).
// Keep2us AFTER the final SCLK before CS rises: manual prose requires4tCLK.
// No assumption that all2us delays can safely become1us.
static constexpr uint32_t EEG_CS_SETUP_US=1;
static constexpr uint32_t EEG_CMD_GAP_US=1;
static constexpr uint32_t EEG_CS_HOLD_US=2;
static constexpr uint32_t EEG_CS_HIGH_US=2;
static_assert(EEG_SPI_HZ==4000000 || EEG_SPI_HZ==8000000,"Verified timing profiles:4/8MHz only");
static_assert(8000000000ULL/EEG_SPI_HZ+1000ULL*EEG_CMD_GAP_US>=1954,"WREG decode interval too short");
static_assert(EEG_CS_HOLD_US>=2,"Do not shorten CS hold below4tCLK");

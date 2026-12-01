/*

Version:
Author: LH Software Group
Copyright
*/
#include "LH001_99.h"
#define DCMODE_EN 1
// void lh001_99_hw_reset()
// {

//   LH001_99_PDEXTRST_SET();
//   for(uint32_t i=0;i<800000;i++);
//   LH001_99_PDEXTRST_CLR();  //reset lh001_99
// 	for(uint32_t i=0;i<1000;i++)
// 	LH001_99_DELAY_10US();
//   LH001_99_PDEXTRST_SET();  //reset lh001_99
//   for(uint32_t i=0;i<10000;i++)
// 	LH001_99_DELAY_10US();

// 	lh001_99_adc_stop();
// 	lh001_99_rdatac_stop();

// }

void lh001_99_adc_go() {
#if ADC_CONV_START_HW
  LH001_99_START_SET();
#else
  SPI_CLR_CS();
  LH001_99_SpiTxRxByte(SPI_CMD_CONV_START);
  SPI_SET_CS();

#endif
}

void lh001_99_adc_stop() {
#if ADC_CONV_START_HW
  LH001_99_START_CLR();
#else
  SPI_CLR_CS();

  LH001_99_SpiTxRxByte(SPI_CMD_CONV_STOP);
  SPI_SET_CS();

#endif
}

void lh001_99_sw_reset(void) {
  SPI_CLR_CS();
  LH001_99_SpiTxRxByte(SPI_CMD_RESET);
  SPI_SET_CS();
  //

  SPI_CLR_CS();
  LH001_99_SpiTxRxByte(SPI_CMD_RESET);
  SPI_SET_CS();

  // dalay(100);
  for (uint32_t i = 0; i < 800000; i++)
    ;
  
  lh001_99_adc_stop();
  lh001_99_rdatac_stop();
}

void lh001_99_reset_fifo(void) {
  SPI_CLR_CS();

  LH001_99_SpiTxRxByte(SPI_CMD_RST_FIFO);
  SPI_SET_CS();
}

void lh001_99_rdatac_start(void) {
  SPI_CLR_CS();

  LH001_99_SpiTxRxByte(SPI_CMD_RDATAC);

  SPI_SET_CS();
}

void lh001_99_rdatac_stop(void) {
  SPI_CLR_CS();

  LH001_99_SpiTxRxByte(SPI_CMD_SDATAC);

  SPI_SET_CS();
}


void lh001_99_write_regs(uint8_t addr, uint8_t *pRegs, uint8_t num) {
  uint8_t *p = pRegs;
  uint8_t reg_addr;
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
  LH001_99_DELAY_10US();
#endif

  reg_addr = addr & 0x1F;
  //
  if (addr < 32) {
    LH001_99_SpiTxRxByte(SPI_CMD_WREG_MSK | reg_addr);
    LH001_99_SpiTxRxByte(num - 1);
    for (uint8_t i = 0; i < num; i++) {
      LH001_99_SpiTxRxByte(p[i]);
    }
  } else if (addr < 63) {
    LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | reg_addr);
    LH001_99_SpiTxRxByte(num - 1);
    for (uint8_t i = 0; i < num; i++) {
      LH001_99_SpiTxRxByte(p[i]);
    }
  } else if (addr == 63) {
    LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | reg_addr);
    LH001_99_SpiTxRxByte(0);
    LH001_99_SpiTxRxByte(0x72);
    LH001_99_SpiTxRxByte(p[0]);
  } else {
    //extend address mapping
    LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
    LH001_99_SpiTxRxByte(0);
    LH001_99_SpiTxRxByte(0x72);
    LH001_99_SpiTxRxByte(0x01);
    //
#if SOFTWARE_SPI_CS
    LH001_99_DELAY_10US();
    SPI_SET_CS();
#endif

#if SOFTWARE_SPI_CS
    SPI_CLR_CS();
    LH001_99_DELAY_10US();
#endif
    //

    if (addr < (64 + 32)) {
      LH001_99_SpiTxRxByte(SPI_CMD_WREG_MSK | reg_addr);
    } else {
      LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | reg_addr);
    }
    LH001_99_SpiTxRxByte(num - 1);
    for (uint8_t i = 0; i < num; i++) {
      LH001_99_SpiTxRxByte(p[i]);
    }
    //
#if SOFTWARE_SPI_CS
    LH001_99_DELAY_10US();
    SPI_SET_CS();

#endif
    //
    //clear address extention
#if SOFTWARE_SPI_CS
    SPI_CLR_CS();
    LH001_99_DELAY_10US();
#endif

    LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
    LH001_99_SpiTxRxByte(0);
    LH001_99_SpiTxRxByte(0x72);
    LH001_99_SpiTxRxByte(0x00);
  }

  //
#if SOFTWARE_SPI_CS
  LH001_99_DELAY_10US();
  SPI_SET_CS();
#endif
}

void lh001_99_read_regs(uint8_t addr, uint8_t *pRegs, uint8_t num) {
  uint8_t *p = pRegs;
  uint8_t reg_addr;
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  reg_addr = addr & 0x1F;
  //

  if (addr < 32) {
    LH001_99_SpiTxRxByte(SPI_CMD_RREG_MSK | reg_addr);
    LH001_99_SpiTxRxByte(num - 1);
    for (uint8_t i = 0; i < num; i++) {
      p[i] = LH001_99_SpiTxRxByte(LH001_99_SPI_TX_DUMMY);
    }
  } else if (addr < 63) {
    LH001_99_SpiTxRxByte(SPI_CMD_RREG_BK1_MSK | reg_addr);
    LH001_99_SpiTxRxByte(num - 1);
    for (uint8_t i = 0; i < num; i++) {
      p[i] = LH001_99_SpiTxRxByte(LH001_99_SPI_TX_DUMMY);
    }
  } else if (addr == 63) {
    LH001_99_SpiTxRxByte(SPI_CMD_RREG_BK1_MSK | reg_addr);
    LH001_99_SpiTxRxByte(0);
    LH001_99_SpiTxRxByte(0x72);
    p[0] = LH001_99_SpiTxRxByte(LH001_99_SPI_TX_DUMMY);
  } else {
    //extend address mapping
    LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
    LH001_99_SpiTxRxByte(0);
    LH001_99_SpiTxRxByte(0x72);
    LH001_99_SpiTxRxByte(0x01);
    //
#if SOFTWARE_SPI_CS
    SPI_SET_CS();
#endif
    //
#if SOFTWARE_SPI_CS
    SPI_CLR_CS();
#endif
    //
    if (addr < (64 + 32)) {
      LH001_99_SpiTxRxByte(SPI_CMD_RREG_MSK | reg_addr);
    } else {
      LH001_99_SpiTxRxByte(SPI_CMD_RREG_BK1_MSK | reg_addr);
    }
    LH001_99_SpiTxRxByte(num - 1);
    for (uint8_t i = 0; i < num; i++) {
      p[i] = LH001_99_SpiTxRxByte(LH001_99_SPI_TX_DUMMY);
    }
    //
#if SOFTWARE_SPI_CS
    SPI_SET_CS();
#endif
    //
    //clear address extention
#if SOFTWARE_SPI_CS
    SPI_CLR_CS();
#endif
    //
    LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
    LH001_99_SpiTxRxByte(0);
    LH001_99_SpiTxRxByte(0x72);
    LH001_99_SpiTxRxByte(0x00);
  }

  //
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
}

void lh001_99_read_data(uint8_t *pData, uint8_t num) {
  uint8_t *p = pData;
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif

  LH001_99_SpiTxRxByte(SPI_CMD_RDATA);
  for (uint8_t i = 0; i < num; i++) {
    p[i] = LH001_99_SpiTxRxByte(LH001_99_SPI_TX_DUMMY);
  }
#if SOFTWARE_SPI_CS

  SPI_SET_CS();
#endif
}

void lh001_99_read_data_nofifo(ADC_DATA_NOFIFO_t *pData, uint32_t chP, uint32_t chN) {
  uint8_t dat[6];

  SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE1));
  SPI_CLR_CS();
  uint8_t val;
  val = (chP << POS_LH001_99_ADCCHCON_PSEL)
        | (chN << POS_LH001_99_ADCCHCON_NSEL);
  SPI.transfer(SPI_CMD_WREG_MSK | ADDR_LH001_99_ADCCHCON);
  SPI.transfer(0);
  SPI.transfer(val);
  SPI.transfer(SPI_CMD_RDATA);
  dat[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat[3] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat[4] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat[5] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  SPI_SET_CS();
  SPI.endTransaction();

  // pData->reserved0 = 0;
  // pData->start = dat[0] >> 4;
  // pData->loffstat = ((dat[0] & 0x0F) << 1) | (dat[1] >> 7);
  // pData->gpio = (dat[1] >> 5) & 0x03;
  // pData->reserved1 = ((dat[1] & 0x1F) << 8) | dat[2];
  pData->data = (dat[3] << 16) | (dat[4] << 8) | (dat[5]);
}

void lh001_99_read_data_nofifo_16ch(ADC_DATA_NOFIFO_t *pData, uint32_t chP, uint32_t chN) {
  uint8_t dat1[6];
  uint8_t dat2[6];

  // V2.1: Conservative command timing (datasheet tSDECODE = 4*tCLK).
  // No SPI call is permitted in an interrupt handler. This routine runs on
  // the acquisition FreeRTOS task. SPI mode 1 and two-chip daisy order stay
  // unchanged. Keep CS asserted through WREG + RDATA.
  SPI.beginTransaction(SPISettings(4000000, MSBFIRST, SPI_MODE1));
  SPI_CLR_CS();
  delayMicroseconds(2); // CS setup margin, task context only
  uint8_t val;
  val = (chP << POS_LH001_99_ADCCHCON_PSEL)
        | (chN << POS_LH001_99_ADCCHCON_NSEL);
  SPI.transfer(SPI_CMD_WREG_MSK | ADDR_LH001_99_ADCCHCON);
  delayMicroseconds(2);
  SPI.transfer(0);
  delayMicroseconds(2);
  SPI.transfer(val);
  delayMicroseconds(2);
  SPI.transfer(SPI_CMD_RDATA);
#if DCMODE_EN
  dat1[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);

  dat2[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
#else
  dat1[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[3] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[4] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[5] = SPI.transfer(LH001_99_SPI_TX_DUMMY);

  dat2[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[3] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[4] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[5] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
#endif
  delayMicroseconds(2); // final SCLK -> CS high, datasheet tSCCS margin
  SPI_SET_CS();
  SPI.endTransaction();

#if DCMODE_EN
  pData->data = (dat1[0] << 16) | (dat1[1] << 8) | (dat1[2]);
  pData++;
  pData->data = (dat2[0] << 16) | (dat2[1] << 8) | (dat2[2]);
#else
  pData->reserved0 = 0;
  pData->start = dat1[0] >> 4;
  pData->loffstat = ((dat1[0] & 0x0F) << 1) | (dat1[1] >> 7);
  pData->gpio = (dat1[1] >> 5) & 0x03;
  pData->reserved1 = ((dat1[1] & 0x1F) << 8) | dat1[2];
  pData->data = (dat1[3] << 16) | (dat1[4] << 8) | (dat1[5]);

  // // 移动到下一个ADC_DATA_NOFIFO_t结构体，即ecg_dat[1]
  pData++;
  pData->reserved0 = 0;
  pData->start = dat2[0] >> 4;
  pData->loffstat = ((dat2[0] & 0x0F) << 1) | (dat2[1] >> 7);
  pData->gpio = (dat2[1] >> 5) & 0x03;
  pData->reserved1 = ((dat2[1] & 0x1F) << 8) | dat2[2];
  pData->data = (dat2[3] << 16) | (dat2[4] << 8) | (dat2[5]);
#endif
}

void lh001_99_read_data_dma_16ch(ADC_DATA_NOFIFO_t *pData, uint32_t chP, uint32_t chN) {
  uint8_t dat1[6];
  uint8_t dat2[6];

  // V2.1: Conservative command timing (datasheet tSDECODE = 4*tCLK).
  // No SPI call is permitted in an interrupt handler. This routine runs on
  // the acquisition FreeRTOS task. SPI mode 1 and two-chip daisy order stay
  // unchanged. Keep CS asserted through WREG + RDATA.
  SPI.beginTransaction(SPISettings(4000000, MSBFIRST, SPI_MODE1));
  SPI_CLR_CS();
  delayMicroseconds(2); // CS setup margin, task context only
  uint8_t val;
  val = (chP << POS_LH001_99_ADCCHCON_PSEL)
        | (chN << POS_LH001_99_ADCCHCON_NSEL);
  SPI.transfer(SPI_CMD_WREG_MSK | ADDR_LH001_99_ADCCHCON);
  delayMicroseconds(2);
  SPI.transfer(0);
  delayMicroseconds(2);
  SPI.transfer(val);
  delayMicroseconds(2);
  SPI.transfer(SPI_CMD_RDATA);
#if DCMODE_EN
  dat1[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);

  dat2[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
#else
  dat1[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[3] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[4] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat1[5] = SPI.transfer(LH001_99_SPI_TX_DUMMY);

  dat2[0] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[1] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[2] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[3] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[4] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
  dat2[5] = SPI.transfer(LH001_99_SPI_TX_DUMMY);
#endif
  delayMicroseconds(2); // final SCLK -> CS high, datasheet tSCCS margin
  SPI_SET_CS();
  SPI.endTransaction();

#if DCMODE_EN
  pData->data = (dat1[0] << 16) | (dat1[1] << 8) | (dat1[2]);
  pData++;
  pData->data = (dat2[0] << 16) | (dat2[1] << 8) | (dat2[2]);
#else
  pData->reserved0 = 0;
  pData->start = dat1[0] >> 4;
  pData->loffstat = ((dat1[0] & 0x0F) << 1) | (dat1[1] >> 7);
  pData->gpio = (dat1[1] >> 5) & 0x03;
  pData->reserved1 = ((dat1[1] & 0x1F) << 8) | dat1[2];
  pData->data = (dat1[3] << 16) | (dat1[4] << 8) | (dat1[5]);

  // // 移动到下一个ADC_DATA_NOFIFO_t结构体，即ecg_dat[1]
  pData++;
  pData->reserved0 = 0;
  pData->start = dat2[0] >> 4;
  pData->loffstat = ((dat2[0] & 0x0F) << 1) | (dat2[1] >> 7);
  pData->gpio = (dat2[1] >> 5) & 0x03;
  pData->reserved1 = ((dat2[1] & 0x1F) << 8) | dat2[2];
  pData->data = (dat2[3] << 16) | (dat2[4] << 8) | (dat2[5]);
#endif
}

void lh001_99_read_data_fifo(ADC_DATA_FIFO_t *pData) {
  uint8_t dat[6];
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  LH001_99_SpiTxRxByte(SPI_CMD_RDATA);
  for (uint32_t i = 0; i < 6; i++) {
    dat[i] = LH001_99_SpiTxRxByte(LH001_99_SPI_TX_DUMMY);
  }
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
  pData->reserved0 = 0;
  pData->start = dat[0] >> 4;
  pData->loffstat = ((dat[0] & 0x0F) << 1) | (dat[1] >> 7);
  pData->gpio = (dat[1] >> 5) & 0x03;
  pData->reserved1 = ((dat[1] & 0x1F) << 8) | (dat[2] >> 2);
  pData->data = ((dat[2] & 0x03) << 22) | (dat[3] << 14) | (dat[4] << 6) | (dat[5] >> 2);
  pData->tail = dat[5] & 0x03;
}


/*!
    \brief initalize ADC

    Related registers: CONFIG1,BUFCON,ADCCTRL, MODCLK
    @param pSetup:
       typedef struct 
        {
            ///Sigma-Delta ADC modulator clock
            ///recommend to use 512K or 128K modulator clock,
            ///hihger modulator has better performance with cost of power
            ///ENUM_LH001_99_ADC_FMODCLK_512K
            ///ENUM_LH001_99_ADC_FMODCLK_128K
            uint32_t Fmodclk;
            ///COFIG1[0]:DR, oversampling rate for sinc3 filter, this is the final data rate
            ///0:Fmodclk/1024
            ///1:Fmodclk/512
            ///2:Fmodclk/256
            ///3:Fmodclk/128
            ///4:Fmodclk/64
            ///5:Fmodclk/32
            ///6:Fmodclk/16
            ///7:Fmodclk/1024
            uint32_t oversample_rate;
            ///ENUM_LH001_99_ADC_SINGLE, single conversion
            ///ENUM_LH001_99_ADC_CONTINOUS, continous conversion
            uint32_t conv_mode;
            ///reference selection
            ///ENUM_LH001_99_ADC_REF_2V, 2v adc internal reference
            ///ENUM_LH001_99_ADC_REF_2V5, 2.5V adc internal reference
            uint32_t ref_sel;
        }LH001_99_ADC_INIT_t; 
*/
void lh001_99_adc_init(LH001_99_ADC_INIT_t *pInit) {
  uint8_t val;

  lh001_99_read_regs(ADDR_LH001_99_MODCLK, &val, 1);
  val &= ~MSK_LH001_99_MODCLK_CD;
  val |= pInit->Fmodclk << POS_LH001_99_MODCLK_CD;
  lh001_99_write_regs(ADDR_LH001_99_MODCLK, &val, 1);


  lh001_99_read_regs(ADDR_LH001_99_BUFCON, &val, 1);
  val &= ~(MSK_LH001_99_BUFCON_EN2P5);
  val |= (pInit->ref_sel << POS_LH001_99_BUFCON_EN2P5) | MSK_LH001_99_BUFCON_AVDD_DIV2 | MSK_LH001_99_BUFCON_ENREF;
  lh001_99_write_regs(ADDR_LH001_99_BUFCON, &val, 1);

  lh001_99_read_regs(ADDR_LH001_99_CONFIG1, &val, 1);
  val &= ~(MSK_LH001_99_CONFIG1_DR | MSK_LH001_99_CONFIG1_SGLESHOT);
  val |= (pInit->oversample_rate << POS_LH001_99_CONFIG1_DR) | (pInit->conv_mode << POS_LH001_99_CONFIG1_SGLESHOT);
  lh001_99_write_regs(ADDR_LH001_99_CONFIG1, &val, 1);

  lh001_99_read_regs(ADDR_LH001_99_ADCCTRL, &val, 1);
  val |= (MSK_LH001_99_ADCCTRL_ADCEN | MSK_LH001_99_ADCCTRL_AMPEN);
  lh001_99_write_regs(ADDR_LH001_99_ADCCTRL, &val, 1);
}

/*!
    \brief PGA initialization

    Related registers: PGAGAIN, PGACTRL, PGACTRL1
    @param pInit 
        typedef struct 
        {
        ///PGA gain setting
        ///ENUM_LH001_99_PGA_PGAGAIN_1 
        ///ENUM_LH001_99_PGA_PGAGAIN_2 
        ///ENUM_LH001_99_PGA_PGAGAIN_3 
        ///ENUM_LH001_99_PGA_PGAGAIN_4 
        ///ENUM_LH001_99_PGA_PGAGAIN_6 
        ///ENUM_LH001_99_PGA_PGAGAIN_8 
        ///ENUM_LH001_99_PGA_PGAGAIN_12
        ///ENUM_LH001_99_PGA_PGAGAIN_24
        ///ENUM_LH001_99_PGA_PGAGAIN_48
        uint32_t gain;
        ///0, do not bypass
        ///1, bypass pga
        uint32_t pga_bypass;
        ///ENUM_LH001_99_PGA_POWER_LP, low power mode
        ///ENUM_LH001_99_PGA_POWER_HP, high power mode
        uint32_t power_mode;
        /// common mode voltage sense function, used for RLD
        ///0, disable
        ///1, enable
        uint32_t comm_sense_en;
        }LH001_99_PGA_INIT_t;
*/
void lh001_99_pga_init(LH001_99_PGA_INIT_t *pInit) {
  uint8_t val;

  val = (pInit->gain) & MSK_LH001_99_PGAGAIN;
  lh001_99_write_regs(ADDR_LH001_99_PGAGAIN, &val, 1);

  lh001_99_read_regs(ADDR_LH001_99_PGACTRL1, &val, 1);
  val &= ~(MSK_LH001_99_PGACTRL1_CHOP | MSK_LH001_99_PGACTRL1_CMSNS);
  val |= (pInit->comm_sense_en << POS_LH001_99_PGACTRL1_CMSNS) | (pInit->pga_chop << POS_LH001_99_PGACTRL1_CHOP);
  lh001_99_write_regs(ADDR_LH001_99_PGACTRL1, &val, 1);

  val = (pInit->pga_bypass << POS_LH001_99_PGACTRL_BYPASS) | (pInit->power_mode << POS_LH001_99_PGACTRL_LP);
  val &= ~MSK_LH001_99_PGACTRL_PD;  //enable PGA
  lh001_99_write_regs(ADDR_LH001_99_PGACTRL, &val, 1);
}

/*!
    @param :LH001_99_LEADOFF_t
        //threshold to determine lead off state
        //LH001_99_LEADOFF_DELTA_1 
        //LH001_99_LEADOFF_DELTA_2 
        //LH001_99_LEADOFF_DELTA_3 
        //LH001_99_LEADOFF_DELTA_4 
        //LH001_99_LEADOFF_DELTA_5 
        //LH001_99_LEADOFF_DELTA_6 
        //LH001_99_LEADOFF_DELTA_7 
        //LH001_99_LEADOFF_DELTA_8 
        //LH001_99_LEADOFF_DELTA_9 
        //LH001_99_LEADOFF_DELTA_10
        //LH001_99_LEADOFF_DELTA_11
        //LH001_99_LEADOFF_DELTA_12
        //LH001_99_LEADOFF_DELTA_13
        //LH001_99_LEADOFF_DELTA_14
        //LH001_99_LEADOFF_DELTA_15
        //LH001_99_LEADOFF_DELTA_16
        uint32_t threshold;
        //current source selection for lead off detection
        //LH001_99_LEADOFF_CURRENT_SOURCE_5nA  
        //LH001_99_LEADOFF_CURRENT_SOURCE_10nA 
        //LH001_99_LEADOFF_CURRENT_SOURCE_25nA 
        //LH001_99_LEADOFF_CURRENT_SOURCE_50nA 
        //LH001_99_LEADOFF_CURRENT_SOURCE_100nA
        uint32_t current;
        //connection for sink current source
        //LH001_99_LEADOFF_SINK_CLOSE 
        //LH001_99_LEADOFF_SINK_AIN0  
        //LH001_99_LEADOFF_SINK_AIN1  
        //LH001_99_LEADOFF_SINK_AIN0_1
        uint32_t sink_cfg;
        //connection for source current source
        //LH001_99_LEADOFF_SOURCE_CLOSE 
        //LH001_99_LEADOFF_SOURCE_AIN0  
        //LH001_99_LEADOFF_SOURCE_AIN1  
        //LH001_99_LEADOFF_SOURCE_AIN0_1
        uint32_t source_cfg;
        //0, disable sink current on RLD
        //1, enable sink current on RLD
        uint32_t rld_sink_en;
        //0, disable leadoff detection on ain0
        //1, enable leadoff detection on ain0
        uint32_t ain0_detect_en;
        //0, disable leadoff detection on ain1
        //1, enable leadoff detection on ain1
        uint32_t ain1_detect_en;
        //0, disable leadoff detection on RLD
        //1, enable leadoff detection on RLD
        uint32_t rld_detect_en; 
*/
void lh001_99_leadoff_init(LH001_99_LEADOFF_t *pInit) {
  uint8_t val;

  val = ((pInit->threshold) << POS_LH001_99_LOCON1_THRESHOLD) | (pInit->current << POS_LH001_99_LOCON1_CURRENT);
  lh001_99_write_regs(ADDR_LH001_99_LOCON1, &val, 1);

  lh001_99_read_regs(ADDR_LH001_99_LOCON2, &val, 1);
  val &= ~(MSK_LH001_99_LOCON2_SINKEN | MSK_LH001_99_LOCON2_SOURCEENB | MSK_LH001_99_LOCON2_RLDLOEN);
  val = (pInit->sink_cfg << POS_LH001_99_LOCON2_SINKEN)
        | (pInit->source_cfg << POS_LH001_99_LOCON2_SOURCEENB)
        | (pInit->rld_sink_en << POS_LH001_99_LOCON2_RLDLOEN);
  lh001_99_write_regs(ADDR_LH001_99_LOCON2, &val, 1);

  lh001_99_read_regs(ADDR_LH001_99_LOCON3, &val, 1);
  val &= ~MSK_LH001_99_LOCON3_DCLOEN;
  val |= (pInit->ain0_detect_en << POS_LH001_99_LOCON3_DCLOEN0)
         | (pInit->ain1_detect_en << POS_LH001_99_LOCON3_DCLOEN1)
         | (pInit->rld_detect_en << POS_LH001_99_LOCON3_DCLOEN2);
  lh001_99_write_regs(ADDR_LH001_99_LOCON3, &val, 1);
}

void lh001_99_reg_dump(REG_DUMP_t *pRegs, uint8_t num) {
  for (uint32_t i = 0; i < num; i++) {
    lh001_99_read_regs(pRegs[i].addr, &(pRegs[i].val), 1);
  }
}

/*! @breif: fucntion to setup test signal frequency
    @param: freq
        ENUM_LH001_99_TEST_FREQUENCY_DC   
        ENUM_LH001_99_TEST_FREQUENCY_0P5HZ
        ENUM_LH001_99_TEST_FREQUENCY_1HZ  
        ENUM_LH001_99_TEST_FREQUENCY_2HZ  
*/
void lh001_99_test_signal(uint32_t freq) {
  uint8_t val;
  lh001_99_read_regs(ADDR_LH001_99_LOCON3, &val, 1);
  val &= ~MSK_LH001_99_LOCON3_TESTFREQ;
  val |= (freq << POS_LH001_99_LOCON3_TESTFREQ);
  lh001_99_write_regs(ADDR_LH001_99_LOCON3, &val, 1);
}


/*! @breif: setup right leg driver 
    @param enable:
        0 - disable right leg driver
        1 - enabel right leg driver
    @param refsel:
        ENUM_LH001_99_RLD_REF_AVDD_DIV2
        ENUM_LH001_99_RLD_REF_EXT  
    @param chop:
        ENUM_LH001_99_RLD_CHOP_CLOSE      
        ENUM_LH001_99_RLD_CHOP_FMOD_DIV32 
        ENUM_LH001_99_RLD_CHOP_FMOD_DIV64 
        ENUM_LH001_99_RLD_CHOP_FMOD_DIV128
*/
void lh001_99_rld_init(uint32_t enable, uint32_t refsel, uint32_t chop) {
  // V2 repair: the archived upstream driver used an uninitialised uint8_t
  // with |= here. Construct a deterministic register value instead.
  // Only the documented RLDCON fields (bits 0..3) are set.
  uint8_t val = (uint8_t)(
      ((enable << POS_LH001_99_RLDCON_EN) & MSK_LH001_99_RLDCON_EN) |
      ((refsel << POS_LH001_99_RLDCON_RLDREFSEL) & MSK_LH001_99_RLDCON_RLDREFSEL) |
      ((chop << POS_LH001_99_RLDCON_CHOPFREQ) & MSK_LH001_99_RLDCON_CHOPFREQ)
  );
  lh001_99_write_regs(ADDR_LH001_99_RLDCON, &val, 1);
}

void lh001_99_spi_daisy_mode(uint32_t enable) {
  uint8_t val;
  val = (uint8_t)LH001_99_USERKEY;
  lh001_99_write_regs(ADDR_LH001_99_USERKEY, &val, 1);
  lh001_99_read_regs(ADDR_LH001_99_CLKCON, &val, 1);
  val &= (~MSK_LH001_99_CLKCON_CLKEN);
  if (enable == LH_ENABLE) {
    val |= (ENUM_LH001_99_CLKCON_OSCOUT << POS_LH001_99_CLKCON_CLKEN);  //output clock
  } else                                                                //disable daisy chain
  {
    val |= (ENUM_LH001_99_CLKCON_OSCINT << POS_LH001_99_CLKCON_CLKEN);  //internal osc only
  }
  lh001_99_write_regs(ADDR_LH001_99_CLKCON, &val, 1);

  lh001_99_read_regs(ADDR_LH001_99_SPICTRL, &val, 1);
  val &= (~MSK_LH001_99_SPICTRL_DAISYIN);
  if (enable == LH_ENABLE) {
    val |= MSK_LH001_99_SPICTRL_DAISYIN /*|MSK_LH001_99_SPICTRL_FIFOEN*/;  //Better use FIFO mode in daisychain
#if DCMODE_EN
    val |= MSK_LH001_99_SPICTRL_DCMODE;
#endif
  }
  lh001_99_write_regs(ADDR_LH001_99_SPICTRL, &val, 1);
}

void lh001_99_adc_channel(uint32_t chP, uint32_t chN) {
  uint8_t val;
  val = (chP << POS_LH001_99_ADCCHCON_PSEL)
        | (chN << POS_LH001_99_ADCCHCON_NSEL);
  //lh001_99_write_regs(ADDR_LH001_99_ADCCHCON, &val, 1);
  SPI_CLR_CS();
  SPI.transfer(SPI_CMD_WREG_MSK | ADDR_LH001_99_ADCCHCON);
  SPI.transfer(0);
  SPI.transfer(val);
  SPI_SET_CS();
}

/*!
    @param code: adc raw code
    @param ref: adc referece in mv, 2000 or 2500
*/
float lh001_99_adc_code2mv(uint32_t code, uint32_t ref) {
  int32_t dat;
  float rlt;
  if (code & (1 << 23))
    dat = (int)((0xFFu << 24) | code);
  else
    dat = (int)code;
  rlt = dat * 2.0f * ref / ((1UL << 24) - 1UL);
  return rlt;
}

void lh001_99_userkey_unlock() {
  uint8_t val;
  val = (uint8_t)LH001_99_USERKEY_F2M;
  lh001_99_write_regs(ADDR_LH001_99_USERKEY, &val, 1);
}


/*
    Enter standby mode
    call lhxxx_wakeup function to wakeup.
*/
void lh001_99_standby(void) {
  uint8_t reg_addr;

  //write PD.all to 0
  lh001_99_userkey_unlock();
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  reg_addr = ADDR_LH001_99_PLTFMPD & 0x1F;
  LH001_99_DELAY_10US();

  //extend address mapping
  LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
  LH001_99_SpiTxRxByte(0);
  LH001_99_SpiTxRxByte(0x72);
  LH001_99_SpiTxRxByte(0x01);
  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  LH001_99_DELAY_10US();

  LH001_99_SpiTxRxByte(SPI_CMD_WREG_MSK | reg_addr);
  LH001_99_SpiTxRxByte(0);
  LH001_99_SpiTxRxByte(0);

  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif


  //write PD.all to 1
  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  LH001_99_DELAY_10US();
  LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
  LH001_99_SpiTxRxByte(0);
  LH001_99_SpiTxRxByte(0x72);
  LH001_99_SpiTxRxByte(0x00);
  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
  LH001_99_DELAY_10US();
  lh001_99_userkey_unlock();

  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  reg_addr = ADDR_LH001_99_PLTFMPD & 0x1F;
  LH001_99_DELAY_10US();
  //extend address mapping
  LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
  LH001_99_SpiTxRxByte(0);
  LH001_99_SpiTxRxByte(0x72);
  LH001_99_SpiTxRxByte(0x01);
  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif
  LH001_99_DELAY_10US();

  LH001_99_SpiTxRxByte(SPI_CMD_WREG_MSK | reg_addr);
  LH001_99_SpiTxRxByte(0);
  LH001_99_SpiTxRxByte(MSK_LH001_99_PLTFMPD_PDALL);
  //LH001_99_SpiTxRxByte((1<<3)|(1<<6)|(1<<5)|(1<<4));


  LH001_99_DELAY_10US();
#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
}

/*
    Any read to LH device will wakeup system
*/
void lh001_99_wakeup(void) {
  uint8_t val;
  lh001_99_read_regs(ADDR_LH001_99_CHIPID, &val, 1);  //read any register to wake up system
  for (uint32_t i = 0; i < 100; i++)
    ;


    //clear address extention
#if SOFTWARE_SPI_CS
  SPI_CLR_CS();
#endif

  LH001_99_SpiTxRxByte(SPI_CMD_WREG_BK1_MSK | 31);
  LH001_99_SpiTxRxByte(0);
  LH001_99_SpiTxRxByte(0x72);
  LH001_99_SpiTxRxByte(0x00);


#if SOFTWARE_SPI_CS
  SPI_SET_CS();
#endif
}

/*
    @param clkSrc: 
        ENUM_LH001_99_OUTCLK_0       
        ENUM_LH001_99_OUTCLK_OSC     
        ENUM_LH001_99_OUTCLK_SYSCLK  
        ENUM_LH001_99_OUTCLK_MODCLK  
        ENUM_LH001_99_OUTCLK_LEADOFF 
        ENUM_LH001_99_OUTCLK_CHOP    
    @param pin:
        ENUM_LH001_99_OUTCLK_DRDY
        ENUM_LH001_99_OUTCLK_INTB
*/
void lh001_99_output_clk(uint32_t clkSrc, uint32_t pin) {
  uint8_t val;
  val = (clkSrc << POS_LH001_99_OUTCLK_SEL) | (pin << POS_LH001_99_OUTCLK_PIN);
  lh001_99_write_regs(ADDR_LH001_99_OUTCLK, &val, 1);
}


/*
    set current source to AIN4 or AIN5
    example: lh001_99_Isource_cfg(1,CURRENT_SOURCE_MAG_50uA,MSK_LH001_99_IEXECON_AIN4)
    @param Isrc:
        typedef enum{
        CURRENT_SOURCE_MAG_100nA = 0,
        CURRENT_SOURCE_MAG_50uA,
        CURRENT_SOURCE_MAG_100uA,
        CURRENT_SOURCE_MAG_250uA,
        CURRENT_SOURCE_MAG_500uA,
        CURRENT_SOURCE_MAG_750uA,
        CURRENT_SOURCE_MAG_1mA,
        }CURRENT_SRC_MAG_t;
    @param channel: 
        - MSK_LH001_99_IEXECON_AIN4, current source connect to AIN4
        - MSK_LH001_99_IEXECON_AIN5, current source connect to AIN5

*/
void lh001_99_Isource_cfg(uint32_t enable, CURRENT_SRC_MAG_t Isrc, uint32_t channel) {
  uint8_t val;
  if (enable > 0) {
    lh001_99_read_regs(ADDR_LH001_99_IEXEMAG, &val, 1);
    if (channel == MSK_LH001_99_IEXECON_AIN4) {
      val &= ~MSK_LH001_99_IEXEMAG_AIN4;
      val |= (Isrc << POS_LH001_99_IEXEMAG_AIN4);
    } else if (channel == MSK_LH001_99_IEXECON_AIN5) {
      val &= ~MSK_LH001_99_IEXEMAG_AIN5;
      val |= (Isrc << POS_LH001_99_IEXEMAG_AIN5);
    }
    lh001_99_write_regs(ADDR_LH001_99_IEXEMAG, &val, 1);


    val = MSK_LH001_99_IEXECON_EN | (channel);
    if (Isrc == CURRENT_SOURCE_MAG_100nA) {
      val |= MSK_LH001_99_IEXECON_EN100N;
    }
    lh001_99_write_regs(ADDR_LH001_99_IEXECON, &val, 1);

  } else {
    val = 0;
    lh001_99_write_regs(ADDR_LH001_99_IEXECON, &val, 1);
    lh001_99_write_regs(ADDR_LH001_99_IEXEMAG, &val, 1);
  }
}

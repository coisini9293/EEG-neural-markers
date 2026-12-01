/*

Version:
Author: LH Software Group
Copyright
*/

#include "spi_port.h"

extern volatile bool data_ready_flag;
extern ADC_DATA_NOFIFO_t ecg_dat;

void stm_lh_spi_init() {

  // //PDEXTRST pin Init
  // rcu_periph_clock_enable(RCU_GPIOB);
  // gpio_mode_set(GPIOB, GPIO_MODE_OUTPUT, GPIO_PUPD_NONE, GPIO_PIN_1);
  // gpio_output_options_set(GPIOB, GPIO_OTYPE_PP, GPIO_OSPEED_50MHZ, GPIO_PIN_1);
  // stm_lh_pdextrst_set();

  // START PIN init
  pinMode(START_PIN, OUTPUT);
  stm_lh_start_clr();

  //-------SPI PORT INIT
  pinMode(SPI_SS, OUTPUT);
  SPI_SET_CS();

  SPI.begin(SPI_SCLK, SPI_MISO, SPI_MOSI);
  SPI.setFrequency(20000000);   // Set the SPI frequency to 1 MHz
  SPI.setDataMode(SPI_MODE1);  // Set the SPI data mode to 0
  SPI.setBitOrder(MSBFIRST);
}

uint8_t stm_lh_spi_txrx8bit(uint8_t tx_byte) {
  uint8_t rx_byte = SPI.transfer(tx_byte);
  delay(1);
  return rx_byte;
}

void stm_lh_delay_10us() {
  delayMicroseconds(10);
}

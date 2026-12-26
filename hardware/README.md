# Hardware Design — KiCad Schematic & 1-Layer PCB

This directory contains the complete KiCad hardware design (`kicad/Mu_Bao_Ho_SPI_duoi.kicad_pro`), custom footprints (`ATGM336H.pretty`, `SHT40.pretty`), fabrication PDFs, and manufacturing outputs (`production/`: Gerbers, drills, BOM, and Pick-and-Place).

## Power Architecture
- **Battery Input:** 2S Li-ion pack (`7.4 V` nominal) monitored by `INA219` (`I2C 0x40`) for EMA-smoothed battery percentage & 4-level buzzer alerts.
- **Regulation:** `Mini560` high-efficiency DC-DC buck converter (`7.4 V → 5.0 V`) + `C1 = 100 µF` decoupling capacitor to suppress RF transmission transients.
- **Rails:** `5.0 V` supplies `ESP32-S3`, `BMI160` (on-board LDO), `ATGM336H`, and PWM buzzer; `3.3 V` supplies `SHT40`, `INA219 VCC`, and `MicroSD (J1)`.

## ESP32-S3-DevKitC-1 (N16R8) Pinout

| ESP32-S3 GPIO | Peripheral | Bus / Function |
| :---: | :--- | :--- |
| `GPIO16` | BMI160 & MicroSD (`J1`) | FSPI `SCK` (`5 MHz` / `4 MHz`) |
| `GPIO17` | BMI160 & MicroSD (`J1`) | FSPI `MOSI` |
| `GPIO8` | BMI160 & MicroSD (`J1`) | FSPI `MISO` |
| `GPIO18` | Bosch `BMI160` | FSPI `CS1` |
| `GPIO15` | MicroSD Slot (`J1`) | FSPI `CS2` |
| `GPIO4` / `GPIO5` | `SHT40` (`0x44`) & `INA219` (`0x40`) | I2C `SCL` / `SDA` (`400 kHz`) |
| `GPIO13` | `ATGM336H` GNSS (`TX`) | `UART1 RX` (`9600 bps`, NMEA 0183) |
| `GPIO14` | Active Buzzer (`J4`) | `LEDC PWM` (volume-adjustable, non-blocking) |
| `GPIO9` | Button 1 — SOS (`J4`, to GND) | `INPUT_PULLUP`, `FALLING` EXTI (hold `≥ 0.8s`) |
| `GPIO10` | Button 2 — Cancel (`J4`, to GND) | `INPUT_PULLUP`, `FALLING` EXTI (clear alarm) |

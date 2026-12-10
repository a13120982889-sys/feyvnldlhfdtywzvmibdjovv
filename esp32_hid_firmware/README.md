# ESP32-S3 USB 键鼠固件

固件通过板上的 UART 口接收指令，通过原生 USB 口向另一端提供标准 HID 键盘和鼠标。连接两根支持数据传输的 USB-C 线。UART 口接脚本机，在 Windows 上显示为 CH340 串口。原生 USB 口接收到输入的电脑。

## 串口协议

串口使用 115200、8N1。每行是一条 ASCII 命令，以 LF 或 CRLF 结尾。成功返回 `OK`，参数或设备错误返回 `ERR <原因>`。

| 命令 | 行为 |
| --- | --- |
| `PING` | 返回 `PONG ESP32S3 HID 2 1`，或在原生 USB 未就绪时返回 `PONG ESP32S3 HID 2 0` |
| `KD <usage>` / `KU <usage>` | 按下或松开十进制 HID 键值。修饰键使用 224–231，可同时保持最多六个非修饰键 |
| `MD <button>` / `MU <button>` | 按下或松开鼠标键。左键为 1，右键为 2，中键为 4 |
| `MM <dx> <dy>` | 相对移动，单轴范围 −127 至 127 |
| `MA <x> <y>` | 绝对定位，双轴范围 0 至 32767 |
| `MW <delta>` | 纵向滚轮，范围 −127 至 127 |
| `JA <jump> <attack> <hold> <extra> <delay> [<gap> <delay> …]` | 以十进制 HID 键值和毫秒提交 1 至 10 次跳攻。每次跳跃键发出后等待 `delay`，再按攻击键。两种键均按住 `hold` 毫秒。`extra` 为 0 时单按攻击键，否则在首次攻击键松开后等待 `extra` 再按一次。下一次跳跃在两键均已松开且经过 `gap` 后开始 |
| `JC` | 取消跳攻，并释放跳攻持有的键 |
| `RA` | 取消跳攻并清空当前键鼠状态。原生 USB 未连接时也可执行 |

USB 挂载状态变化及控制端连续 6 秒未发送有效命令时，固件释放按键和鼠标键。需要持续按住时，控制端可周期性发送 `PING`。

`JA` 接收后立即确认。`hold` 范围为 20–200，`extra` 为 0 或 20–150，`delay` 和 `gap` 为 0–5000。单行上限为 127 字节。

## 编译

使用 Arduino CLI 和 Espressif Arduino 核心 3.3.7。在固件目录运行：

```powershell
arduino-cli core install esp32:esp32@3.3.7 --additional-urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli compile --fqbn esp32:esp32:esp32s3:USBMode=default,CDCOnBoot=default,FlashMode=dio,FlashSize=16M,PSRAM=disabled,PartitionScheme=app3M_fat9M_16MB --output-dir build .
```

使用分开的镜像时，ESP32-S3 引导加载程序写入 `0x0000`，分区表写入 `0x8000`，Arduino 核心附带的 `boot_app0.bin` 写入 `0xe000`，应用写入 `0x10000`。编译生成的合并镜像从 `0x0000` 开始。

已使用同一分区布局的板子可单独更新 [应用镜像](flash/app.bin) 到 `0x10000`。镜像大小为 382688 字节，SHA-256 为 `4d6eeff9db53de737349f98e738c1aa3aaa8c1256641e10a57114ba3399d1179`。

[合并镜像](flash/esp32_hid_firmware.bin) 大小为 448224 字节，可从 `0x0000` 烧录。镜像使用 DIO、80 MHz、16 MB Flash，关闭 PSRAM。SHA-256 为 `988974866c7489e2659d60f91fa1a804320088af5f507394898dc1426adee6fa`。

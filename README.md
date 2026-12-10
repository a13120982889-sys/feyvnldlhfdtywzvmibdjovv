# Halcyon 源码快照

收录当前 Windows 版的程序入口、定位与打怪模块、输入后端、默认巡逻、ESP32 源码和测试。

## 项目入口

- 应用入口是 `ceshi_latest.py`，Python 依赖列在 `requirements.txt`。
- 定位和识别在 `vision_module/`，输入后端在 `input_driver/`，游戏机端程序在 `被控端/`。
- 单测在 `tests/`。部分测试会使用本地样本或模型。

这是供阅读和开发的源码快照。启动和实机识别需要另外准备本地模型、地图及模板、设备后端和授权服务。公开副本省略了机器配置、游戏素材、模型权重、日志、二进制文件、开发授权旁路和独立的自动测谎工具。

授权客户端读取 `HALCYON_LICENSE_USER_ID`、`HALCYON_LICENSE_SIGN_KEY`、`HALCYON_LICENSE_DOMAIN`、`HALCYON_LICENSE_PING_PATH`、`HALCYON_LICENSE_API_PATH` 和 `HALCYON_LICENSE_CHECK_PATH`。旧版兼容模型和完整性清单的本地密钥由 `HALCYON_MODEL_KEY_HEX` 提供。双机连接可用界面配对码或 `HALCYON_LAN_TOKEN`，两机配置应一致。可通过 `HALCYON_WZ_LAB_ROOT`、`HALCYON_WZ_SPLIT_ROOT` 和 `HALCYON_WZ_IMAGE_ROOT` 指定本地 WZ 工作目录。

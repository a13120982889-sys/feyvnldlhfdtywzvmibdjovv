# JuVon-Maple-Auto 3.9.2

2026 年 12 月 12 日的 Windows 源码版本。包含 V7 ONNX 权重、独立人物定位、一键多帧采集和旧模板清理。仓库已设为私有。历史提交和回滚标签保留。

本次修复了名牌边框超出画面引起的失锁。人物贴近左右边缘时，只要完整字形仍可见并通过强校验，就按原模板偏移定位脚底，只显示画面内的名牌框。字形被截断时不会仅凭半个名字确认身份。

## 下载与运行

在 Releases 中下载 `JuVon-Maple-Auto-3.9.2-20261212.zip`。只需要人物定位时，下载 `JuVon-Player-CV-3.9.2-20261212.zip`，单独的使用说明见 [人物定位 CV](人物定位CV.md)。

这是源码和模型包。完整应用需要本地授权服务、地图和模板、区域辅助模型及设备后端。压缩包不含个人配置、历史实机日志、私有密钥、开发授权旁路、游戏素材、预装 Python 环境或编译好的 Windows 程序。仓库保留以往已提交的历史日志，专用下载包已排除这些文件。

1. 在 Windows 上使用 Python 3.10 创建 `.venv`，通过该环境的 `python -m pip install -r requirements.txt` 安装依赖。主入口是 `ceshi_latest.py`，可用 `run_main.bat` 启动。`JuVon-Maple-Auto.cs` 是可选的启动器源码。
2. 权重位于 `vision_module/vision_assets/juvon_cw_v7_640.onnx`。首次部署时将 `vision_config.v7.json` 复制为 `_data/vision_config.json`，目录不存在时先创建。已有配置请只合并示例中的五个字段，保留原有设备和采集设置。默认示例使用 640 输入、整帧检测和 0.30 置信度。
3. 主程序的授权服务配置来自 `HALCYON_LICENSE_USER_ID`、`HALCYON_LICENSE_SIGN_KEY`、`HALCYON_LICENSE_DOMAIN`、`HALCYON_LICENSE_PING_PATH`、`HALCYON_LICENSE_API_PATH` 和 `HALCYON_LICENSE_CHECK_PATH`。旧版兼容模型及清单使用 `HALCYON_MODEL_KEY_HEX`。双机连接可使用界面配对码或 `HALCYON_LAN_TOKEN`。可选地图读取器使用 `HALCYON_WZ_LAB_ROOT`、`HALCYON_WZ_SPLIT_ROOT`、`HALCYON_WZ_IMAGE_ROOT`。请在部署环境单独配置密钥。

## 人物采集

在「操作 → 识别」中开启视觉识别。底栏角色名与场景名牌清晰可见时，程序可自动建立人物模板，不依赖 YOLO 人物候选框。换装时可在空旷平台点击「一键采集」，程序会移动和施放技能，群攻模式会分别使用单攻和群攻键。运行中点击该按钮会先暂停打怪，采集成功且重新锁定后才恢复。

技能过程图与身份模板分开保存。自动清理默认保留同一角色最近 3 套自动模板。手动点击「清理旧模板」会询问是否只保留当前模板，保护手动标定和其他角色。

## 验证与回滚

- 在独立目录将发布源码与本地测试所需资源组合，648 项测试通过。只用源码包执行全套测试时，部分用例需要自行提供地图、模板或区域模型。
- 人物定位独立包可运行 `python -B -X utf8 -m unittest discover -s tests`，共 103 项。
- V7 权重 SHA-256 为 `1bae1e2e17fce1822273dbdac62f4e80c61a479d531fdfa985289aa0c6c391e7`。权重由 Ultralytics 导出，模型内嵌许可标识为 AGPL-3.0。
- 上一版提交为 `98e2767e0047bd22e1ae75c0e9f4c3f5e4108445`。更早的恢复步骤见 [版本登记](ROLLBACK.md)。

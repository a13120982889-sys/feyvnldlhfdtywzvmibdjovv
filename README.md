# JuVon-Maple-Auto 3.9.3

2026 年 12 月 13 日发布的 Windows 源码版本。包含 V7 ONNX 权重、独立人物定位、一键多帧采集和旧模板清理。

## 巡逻与战斗预览

- 普通攻击和群攻优先清理当前层巡逻坐标内的活怪。怪物在红框外时会先追近，在攻击距离内重新确认后才出招。
- 开启「操作 → 打怪模式 → 坐标范围内无怪原地等待」后，清完留在原地。关闭后，确认清空再恢复巡航。等待模式下轻微越界也会在连续确认后回到区间。
- 普通攻击优先延续当前攻击方向。有怪短暂漏检时，已发出的转身按键只保持原定时长，减少左右反复切换。红框外仍有可追目标时，出招冷却结束后可以直接转追。
- 两个预览同步显示名牌到目标的虚线、距离和同层参考线。战斗时短暂保持人物框、范围框等标记。显示缓冲不会作为新的出招依据。

## 下载与运行

从 [3.9.3 发布页](https://github.com/a13120982889-sys/feyvnldlhfdtywzvmibdjovv/releases/tag/v3.9.3-20261213) 下载主程序源码包或独立人物定位包。人物定位的用法见 [人物定位 CV](人物定位CV.md)。

这是源码和模型包。完整应用需要本地授权服务、地图和模板、区域辅助模型及设备后端。压缩包不含个人配置、历史实机日志、私有密钥、开发授权旁路、游戏素材、预装 Python 环境或编译好的 Windows 程序。仓库保留以往已提交的历史日志，专用下载包已排除这些文件。

1. 在 Windows 上使用 Python 3.10 创建 `.venv`，通过该环境的 `python -m pip install -r requirements.txt` 安装依赖。主入口是 `ceshi_latest.py`，可用 `run_main.bat` 启动。`JuVon-Maple-Auto.cs` 是可选的启动器源码。
2. 权重位于 `vision_module/vision_assets/juvon_cw_v7_640.onnx`。首次部署时将 `vision_config.v7.json` 复制为 `_data/vision_config.json`，目录不存在时先创建。已有配置请只合并示例中的五个字段，保留原有设备和采集设置。默认示例使用 640 输入、整帧检测和 0.30 置信度。
3. 主程序的授权服务配置来自 `HALCYON_LICENSE_USER_ID`、`HALCYON_LICENSE_SIGN_KEY`、`HALCYON_LICENSE_DOMAIN`、`HALCYON_LICENSE_PING_PATH`、`HALCYON_LICENSE_API_PATH` 和 `HALCYON_LICENSE_CHECK_PATH`。旧版兼容模型及清单使用 `HALCYON_MODEL_KEY_HEX`。双机连接可使用界面配对码或 `HALCYON_LAN_TOKEN`。可选地图读取器使用 `HALCYON_WZ_LAB_ROOT`、`HALCYON_WZ_SPLIT_ROOT`、`HALCYON_WZ_IMAGE_ROOT`。请在部署环境单独配置密钥。

## 人物采集

在「操作 → 识别」中开启视觉识别。底栏角色名与场景名牌清晰可见时，程序可自动建立人物模板，不依赖 YOLO 人物候选框。换装时可在空旷平台点击「一键采集」，程序会移动和施放技能，群攻模式会分别使用单攻和群攻键。运行中点击该按钮会先暂停打怪，采集成功且重新锁定后才恢复。

技能过程图与身份模板分开保存。自动清理默认保留同一角色最近 3 套自动模板。手动点击「清理旧模板」会询问是否只保留当前模板，保护手动标定和其他角色。

## 验证与回滚

最后一轮转身与边界修复已经通过离线模拟，尚未在游戏中实测。

- 在独立目录将发布源码与本地测试所需资源组合，698 项测试通过。只用源码包执行全套测试时，部分用例需要自行提供地图、模板或区域模型。
- 人物定位独立包可运行 `python -B -X utf8 -m unittest discover -s tests`，共 103 项。
- V7 权重 SHA-256 为 `1bae1e2e17fce1822273dbdac62f4e80c61a479d531fdfa985289aa0c6c391e7`。权重由 Ultralytics 导出，模型内嵌许可标识为 AGPL-3.0。
- 上一版提交为 `80f4bb25c12ad6a71c063c4cab35a4be2fcc34d7`。更早的恢复步骤见 [版本登记](ROLLBACK.md)。

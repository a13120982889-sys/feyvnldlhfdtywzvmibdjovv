# JuVon 人物定位 CV 模块

把游戏的完整 BGR 画面逐帧交给 `StandaloneRoleTracker`，即可读取本人脚底坐标、人物框、名牌框和头部特征框。首次运行通过底栏名字找到场景中的本人，不需要人物 YOLO 权重。示例只读取本地录像，不连接游戏、不发送按键。

### 3.9.2 贴边识别

人物贴近左右边缘时，只要完整字形仍可见并通过强校验，就按原模板偏移定位脚底，只显示画面内的名牌框。字形被截断时不会仅凭半个名字确认身份。 新增的边缘测试使用合成画面，覆盖左右边缘、文字不全、相似字形、界面排除区域和名牌框显示。

## 用一段录像验证

建议使用 Python 3.10 或 3.11。解压后在含有 `player_cv_demo.py` 的目录中运行以下 PowerShell 命令。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests
.\.venv\Scripts\python.exe -B -X utf8 player_cv_demo.py "D:\video\sample.mp4" --state .\demo-state --frames 300 > positions.jsonl
```

将录像路径换成自己的文件。优先用 1366 × 768、包含底栏职业和名字、能看见角色脚下名牌的原始画面。保留数秒无遮挡的站姿。无须提供角色名。默认按录像帧率播放，元数据异常时加 `--fps 25`。标准输出每行一个 JSON 对象，诊断信息输出到标准错误流。模板会写入 `demo-state/_data/standalone_role_templates/`。换一段录像做冷启动测试时可换一个空的 `--state` 目录。

## 接入已有的 Python 采集循环

```python
import time
from vision_module.standalone_role import StandaloneRoleTracker
from vision_module.standalone_role_assets import StandaloneRoleAssets

def locate(frames):
    tracker = StandaloneRoleTracker(StandaloneRoleAssets("local-state"))
    try:
        for frame in frames:  # 实时采集的 H × W × 3 uint8 BGR 数组
            stamp = time.monotonic()
            r = tracker.update(frame, stamp, stream_epoch=1)
            if r.bbox is not None and r.feet is not None:
                print("直接定位", r.feet, r.bbox, r.feature_score)
            elif r.predicted_feet is not None:
                print("短时预测", r.predicted_feet, r.prediction_source)
            else:
                print("未知", r.calibration_message)
    finally:
        tracker.close()
```

同一视频流复用同一个实例。已有采集时间戳时，直接传入同一单调时钟下的秒数。不要给重复帧重新打时间戳。断开重连时递增 `stream_epoch`，已知地图时可传 `map_id`。首次 OCR 和全屏搜索异步执行，第一帧通常没有结果。

## 如何读结果

| 字段 | 含义 |
|---|---|
| `bbox`、`feet` | 当前画面的定位框和脚底点。框为左上角 x、y、宽、高，原点在画面左上角，单位为像素。 |
| `nameplate_box`、`feature_bbox` | 名牌框与帽子、头发等上半身特征框。两项可能单独缺失。 |
| `score`、`feature_score` | 定位与局部特征匹配分数。分数不能当成角色身份正确的概率。 |
| `predicted_feet`、`prediction_source` | 短暂遮挡时给出的估计位置与来源。预测不能用于更新本人模板。 |
| `last_bbox`、`calibrated` | 历史框和模板可用状态，均不能证明当前帧已锁定。 |
| `facing`、`pose_status` | 朝向和校准状态。自动模板需要移动证据，朝向为空时应保留未知。 |

## 定位过程和源码入口

1. **核对身份**。管理器从 `maple_auto_identity.py` 读取底栏角色名，排除职业名，截取字形，在主画面用 OpenCV 搜索相同字形。重复候选、角色资料卡和文字复核失败的帧会被舍弃。
2. **采集外观**。以场景名牌向上估计人物范围。以 768 高画面为例，常见取景框为 68 × 68 或 68 × 96。它是几何估计，特别高的装扮、横向技能和非标准界面可能超出范围。`maple_auto_feature.py` 比较多帧稳定细节并用 GrabCut 提取特征区域。
3. **保存模板**。`standalone_role_assets.py` 将名牌、全身、特征、掩码和几何偏移写入新目录，再切换 `active_profile.json`。自动标定成功会对同名角色执行历史清理，默认保留 3 套，保留手动标定及其他角色。请使用独立目录，勿与正在运行的应用共用。
4. **连续定位**。`standalone_role.py` 负责状态管理。底层的 `player_localization_standalone/src/vision/` 包含名牌笔画验证、服饰比对、相机先验和运动估计。遮挡时可短暂预测，失去足够证据后返回未知。
5. **可选姿态采集**。`maple_pose_capture.py` 提供采样逻辑及接口，示例没有连接输入设备。主程序的左右走、跳跃各选最多 3 张，两个技能各选最多 8 张可用于比对的姿态，另各留最多 12 张过程图。长特效会等待外观恢复，单次技能最长约 15 秒。仅供回看的 `skill_*.png` 不参与身份比对，完全遮挡期间的截图可能沿用上一位置。

## 使用边界和排查

- 本包只含定位代码、示例和合成测试，不含游戏截图、角色模板、地图资源、授权信息、设备后端或 V7 模型。基础屏幕定位可单独运行。
- 画面裁掉底栏、名字被遮挡、字体缩放不同或 OCR 不稳定时可能无法自动初始化。先核对视频画幅，再检查名牌是否清晰。短名、特殊字符、不同语言界面需另行测试。
- `cw_minimap.py` 的部分黄点观测依赖可选的 `templates/player_dot.png`。世界坐标投影还需匹配的地图几何。默认示例不提供这些文件，不能把屏幕像素直接当作地图坐标。
- `standalone_role_geometry.py` 是外部地图读取器的可选适配层。只做屏幕定位时不需要启用。第三方依赖按各自许可使用。
- 本次独立包 103 项单测通过。上一版的一次冷启动回放中，45 帧里 33 帧有直接定位，12 帧未知。这个样本含初始化时间，不能视为通用准确率。

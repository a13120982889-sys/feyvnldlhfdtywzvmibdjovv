# 版本登记

## 2026-12-12 修复前基线

- Git 标签为 `rollback/20261212-1542-pre-fixes`，上一个公开版本为 `4d3bff4`。
- 记录当前名牌接力诊断、日志轮转及默认关闭的 `geometry_only` 参数。保留修复前的巡航、定位与出手行为。
- 可用 `git rev-parse rollback/20261212-1542-pre-fixes^{commit}` 查询对应提交。若要单独查看或恢复源码，可在新目录执行下方命令，不影响正在使用的工作区。

```sh
git clone --branch rollback/20261212-1542-pre-fixes --single-branch https://github.com/a13120982889-sys/feyvnldlhfdtywzvmibdjovv.git Halcyon-baseline
```

公开源码延用 README 的脱敏规则。原机另存同一时点的完整本地快照与 SHA-256 校验清单，包含运行环境、私有配置和本地资源。恢复本机环境时优先将该快照解压到独立目录核对，避免覆盖后续更改。

## 2026-12-12 第一轮修复

- 在 `codex/halcyon-repairs-20261212` 上发布，基线为 [9474785](https://github.com/a13120982889-sys/feyvnldlhfdtywzvmibdjovv/tree/9474785ede6d694a9aa9dbab51fc4c90fe92340d)。保留基线标签和默认巡航算法，未启用实验开关。
- 黄点位置、置信度和采集时间取自同一帧。局部匹配不足 0.70 时查全图，超过 250 毫秒或换采集会话的结果不参与巡航。丢点宽限只用一次，站桩禁用盲走。站桩和巡航到点的纵向判定统一为上 3、下 1 个小地图像素。
- 动态小地图遮罩与固定界面遮罩分开管理。重新连接会重置跟踪、平滑和身份状态。闪现只在输入后端确认发出后，按采集时间撤销旧定位，落点仍靠视觉复核。
- 单体攻击在支持死亡识别时核查同帧活怪和死亡框。朝向和补刀记录按地图、角色、采集会话隔离。方向点按期间不延长站定窗口。
- 发送请求被拒时不记为已提交，也不消耗对应冷却。主动停止和采集暂停会撤销排队操作，保留抬键。普通巡航交接仍可保留已经提交的连击。
- 本机 Python 3.10 完整环境通过 625 项测试。另在独立目录将公开源码与本地测试资源组合，625 项通过。以下 71 项回归测试仅需相应 Python 依赖。直接在缺少本地地图、模板等资源的源码快照中运行全套测试会有缺件错误。未操作实机或验证游戏内效果。

```powershell
python -B -X utf8 -m unittest discover -s tests
```

只跑本轮涉及的模块时，在仓库根目录执行以下命令。

```powershell
$env:PYTHONPATH = (Get-Location).Path + ';' + (Join-Path (Get-Location) 'tests')
python -B -X utf8 -m unittest test_patrol_observation_regressions test_command_scope test_minimap_scope test_dispatch_rejection test_combat_scope_regressions test_capture_freshness test_directional_single_tap_timing
```

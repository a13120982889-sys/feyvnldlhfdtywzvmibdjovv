# 版本登记

## 2026-12-12 修复前基线

- Git 标签为 `rollback/20261212-1542-pre-fixes`，上一个公开版本为 `4d3bff4`。
- 记录当前名牌接力诊断、日志轮转及默认关闭的 `geometry_only` 参数。保留修复前的巡航、定位与出手行为。
- 可用 `git rev-parse rollback/20261212-1542-pre-fixes^{commit}` 查询对应提交。若要单独查看或恢复源码，可在新目录执行下方命令，不影响正在使用的工作区。

```sh
git clone --branch rollback/20261212-1542-pre-fixes --single-branch https://github.com/a13120982889-sys/feyvnldlhfdtywzvmibdjovv.git Halcyon-baseline
```

公开源码延用 README 的脱敏规则。原机另存同一时点的完整本地快照与 SHA-256 校验清单，包含运行环境、私有配置和本地资源。恢复本机环境时优先将该快照解压到独立目录核对，避免覆盖后续更改。

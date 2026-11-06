# 第二轮优化撤回与维护版验证

“训练任务”指 25 个注册任务这个集合；“整任务 wall time”指每次任务从初始化、规划到控制、物理执行、指标和记录的完整耗时。控制器耗时只是其中一部分。另一个 UI 补充矩阵只有 4 个任务 × 3 个 seed，且使用 realtime_nominal frame，不应把这两个统计组当成同一组横向比较。每组内部的新旧对照采用相同任务、seed 和配置。

由于第二轮存在未定位的整任务变慢，已撤回 `production_changes.patch` 的全部生产改动。第一轮最小 MuJoCo Jacobian 流程、复用工作数组和重复诊断消除继续保留，EMA 系数保持 10。未放宽目标、约束、可行性标准或成功判定。

工作区控制器在实验后新增了候选发布验收与诊断字段，不能整文件覆盖旧快照。本次使用逐补丁反向应用，撤回前后新增内容与基线的文本差异逐项核对相同，完整保留后续工作。证据见 `restore_manifest.json` 和 `before_controller.py`；没有使用 git reset/checkout。

撤回后通过原有 `_run_condition` / PresetSimulationBackend 重跑四条重点训练闭环，与保留的前轮 baseline 比较：方瓶 seed 1 strict、锅/梨 seed 2 strict、圆瓶 seed 0 tolerance、方瓶 seed 0 tolerance。四条的全部 NPZ 数组、初始状态、solver status、阶段、完整任务判定、多频率指标和 physics SHA-256 均一致。合计 974 个控制周期、94,975 个实际物理步。方瓶 tolerance 的原有失败同样保留，未出现新增失败。

扩展测试首次运行 286 passed、2 failed；执行期间后续工作修改了两项 SO3 测试夹具的初始释放角。针对当前夹具，撤回前代码与撤回后代码均 2/2 passed，整个 boundary-governor 文件最新复测 30/30 passed。本次没有修改这些测试夹具。初次失败和后续通过的 JUnit 均保留，见 `verification.json`。语法与 whitespace 检查通过。

这一处理撤掉了未解释的第二轮性能风险；不把轨迹相同等同于整体速度不变，也不承诺系统 wall time 在所有负载下恒定。后续候选需在相同训练任务与配置下同时核对行为、控制器和完整任务耗时，未解决的整体回退不能作为默认实现。

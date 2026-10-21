# 当前300例：四组PRE搜索，初始点外最多16次，完成后关机

用户授权对刚完成POST标注的300例，分别执行A／B／T0／T1一次PRE搜索，并在全部实验完成后关机。本协议保持原25＋5组别，不增加随机搜索、完整真值、额外算法重复或新的核／先验。

## 输入与执行

输入 `analysis_results/tolerance_cohort_post_extra8_20261012/post_labels.json`。每例固定其中POST，PRE30°探测六维累计峰值，上取整到5°倍数并封顶30°。初始盒为全0、最大盒、逐维最大其余0、逐维0其余最大，稳定去重；初始点之外最多16次，自然耗尽网格则提前停止。不使用无改善、见证点或CEI阈值早停。

Panda，全域随机化，实时名义系，纯运动学统一正式后端，H1、速度损失、EMA0、IPOPT20，无离线CPU截止。完整轨迹最小桌面净空≥5mm才合格。忽略桌面终止以记录完整指标；优化器与其他硬约束不放宽。保留失败速度只允许完整、其他约束合格、仅桌面验收失败的轨迹，包括接触／穿透；不使用部分速度或前缀距离。

| 组别 | 约束建模 | 速度观测 |
| --- | --- | --- |
| A | 最终资格GP分类器 | 仅合格完整速度 |
| B | 最终资格GP分类器 | A＋完整桌面失败速度 |
| T0 | 运动学可解分类器＋连续净空GP | 仅合格完整速度 |
| T1 | 运动学可解分类器＋连续净空GP | T0＋完整桌面失败速度 |

直接复用 `FullTableSuccessSearch`、`FullTableThreeModelSearch` 和作者Spearmint。作者核、先验、输入变换、EI与推断不改，burnin100、MCMC10、reburnFalse。速度由共同合格初始点确定并冻结归一化；净空由共同完整初始点确定，尺度下限1mm并冻结。主随机种子20261012，每例配对派生同一搜索种子，各模型随机流独立保存。四组EI incumbent仅取合格最好速度。

十路进程各负责一个seed，数值库单线程。每seed四组顺序执行，共享逐点原始后端缓存；其他组已经查询的点不会自动进入当前组模型，只有该组ask选择后才读取。缓存命中仍计完整逻辑查询预算。记录每次ask／tell、反馈耗时和缓存命中；实际反馈耗时在组间摊销，不能将后跑组的缓存耗时误当独立运行提速。

每次查询持久化模型、RNG、观测与时序；每组保存选择盒、速度、初始／自适应计数和完整轨迹证据。旧POST及此前实验保持原样，新的搜索脚本不新增仿真／控制循环。冻结来源、协议、后端／算法代码、依赖与作者实现摘要，修改条件拒绝原地恢复。

## 审计与关机

每seed核对PRE0复现原POST速度、共同初始顺序、唯一查询、预算、范围、原始SHA256、初始化／名义分支、合格5mm、速度训练集合及无未来／部分观测。300例×4组全部完成且每例审计通过后，导出 `pre_labels.json`、`audit.json` 与 `completion.json`。

仅显式 `--shutdown-on-success` 会请求关机。关机前再次核对300例／1200组以及清单、审计与manifest摘要，先同步输出，再请求系统在一分钟后正常关机。任何运行、审计或关机权限错误保留检查点，不强制关机、不忽略系统抑制器。`shutdown.json`记录请求结果；已成功请求的批次再次查看／恢复不会重新请求关机。

运行期间可在输出目录创建 `NO_SHUTDOWN` 标记取消关机而继续实验；标记将在实际请求前检查。若关机已经被系统排程，可用系统 `shutdown -c` 取消。

## 输出与命令

输出 `analysis_results/tolerance_cohort_pre_four_cbo_extra16_20261012/`：manifest、summary、progress、pre_labels、audit、completion、shutdown及逐例 `cases/<任务>/seed_XXXXX/`。其 `pre/` 含30°探测、初始域、共享原始trial、时序和各组 `search/<a|b|t0|t1>_000.json`；实例根保存各组selection和case_audit。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl /snap/astral-uv/current/bin/uv run python benchmark_cohort_pre_cbo_ablation.py --workers 10 --additional-budget 16 --shutdown-on-success
```

再次运行相同命令可恢复断点。`--prepare-only`只校验和准备配置，不运行实验、不关机。后台日志保存为输出目录 `run.log`。

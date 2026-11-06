# 重构LIBERO数据离线容差标注：每任务前5成功demo

状态：运行中。日期：2026-11-06。

## 协议

40任务各按原demo编号取前5条成功名义轨迹，共200条。不是benchmark回合，重构运行seed不作为demo身份。原数据只读，标签写新run。
APP/EXEC按语义表分轴0/5/15/30度作为连续搜索上限，六向按负/正重复；严格0轴不得释放，ENG/DIS0。mask相同但角度不同的语义子任务仍分别路由。
复用最新DSP三模型贝叶斯搜索和唯一run_counterfactual_trial。结构化初始化+每子任务追加16查询，按整段平均关节速度选完整合格观测。完整机器人碰撞几何含固定基座、自碰撞、有限XY桌面高度几何，净空5mm。零物理步、不加载任务物体/家具、无模型推理，保持原20Hz动作/手指/名义参考与阶段。
默认IPOPT20次迭代、delta_q²权重1/释放增量权重10；未找到合格标签与基础设施/适配错误单列。6个本地CPU进程；服务器不使用。

## 本地源数据地址

- 本次输出：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106`。
- 200条来源清单：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/selection.json`，逐条包含源目录、recording/report SHA、demo和LeRobot episode_index。
- 冻结语义表：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/authored_tolerances_deg.json`。
- 原LeRobot索引：`/media/czl/sata/franka_my_code/openpi/data/lerobot/caozilin/libero_reconstructed_full_20261101/meta/reconstruction_sources.json`。
- 全量请求/源码SHA（启动后）：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/annotation_request.json`。
- 执行/进度：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/pipeline_process.json`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/pipeline_state.json`、`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/annotation.log`。
- 每条输出：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/<suite>/task_XX/demo_N/`，保存prepared_input.json、逐子任务annotation.json/evaluations/*/trial.json、annotation_status.json和有合格解时tolerance_labels.json。
- 最终审计：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/annotation_independent_final_audit.json`（完成后）。

## 验证与边界

34项相关测试通过，覆盖5/15度BO候选与断点恢复、严格轴、200条确定性选样、旧0/30域回归、统一后端零物理步；编译通过。正式启动前在所选Spatial04/demo0真实检查。
此前Long06/07固定基座和Goal03手指净空问题仍按原5mm门限记录，不自行排除基座或放宽约束。no_feasible_label不等同程序错误，也不等同已证明全域不可行。

真实集成检查：Spatial04/demo0的28次查询、实际IPOPT六向边界和逐帧弧度标签通过；Long06白杯/布丁分轴5/15度路由通过。证据：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/initial_authored_caps_integration_audit.json`。此范围不代表全200完成。

## 运行中发现与阶段性诊断

15条无标签快照均被手指/桌面5mm净空拒绝，包含49次求解不完整查询；另有50条Object桌面提取adapter_error，单列，不能称为搜索无解。详见 `/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_reconstructed_authoredcaps_dsp16_first5pertask_20261106/UNLABELED_DIAGNOSIS.md` 与原始JSON。批次仍在执行，最终不能在存在适配错误时标记全200完成。

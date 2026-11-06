# LIBERO：逐帧相对零容差基线的净空规则

状态：代码已接入，小样本与独立审计通过；没有启动新的200条批量标注。旧200条记录保持原位，旧50条Object桌面元数据适配错误不由本次规则解决。

## 用户规则与范围

按用户2026-11-06截图（同目录requested_rule.png）：先计算每帧零容差运动学净空c0_t，设req_t=min(0.005,c0_t)，候选g=min_t(c_t-req_t)，接受R=1且g>=-epsilon。R仍为完整可解、有限、满足原运动学约束且无自碰撞；桌面接触不再单独覆盖该相对验收。epsilon默认1e-6m（1微米），仅用于数值波动，CLI参数--clearance-epsilon-m；epsilon写入请求与身份SHA。基线已有负净空时允许保持，因此此协议是相对基线不恶化，不等同于绝对不碰桌/5mm安全保证。

本次默认启用范围为MuJoCo项目的LIBERO离线适配器。其他已有MuJoCo标注入口仍沿用原绝对阈值（包括已存在的白板特例）。底层是同一个正式FK/IK后端，没有新增执行循环、物体场景或物理步进；手工5/15/30度上限、阶段与速度目标保留。

沿用现有逐子任务DSP的录制初态重置协议。先对每个不重叠子任务块做零容差回放，所有块合起来恰好覆盖一次整回合源帧；所有基线先完成，再开始搜索。每个候选与对应基线使用相同块、初态、帧号、手指、阶段与求解器设置。没有改成另一种跨子任务连续执行协议。搜索初始化中的零点复用相同基线result，不重复计算。若基线无法完整求解/不满足其他运动学条件，写baseline_unavailable，不伪造未完成帧的c0。

## 贝叶斯影响与实现

目标GP仍学习平均关节速度，分类器仍学习R。净空GP显式改用clearance_margin_m=g+epsilon，阈值0；minimum_clearance_m继续保存真实绝对净空，baseline_relative_g_m保存未加epsilon的g。采集函数仍为EI_min(V)*P(R=1)*P(g+epsilon>=0|R=1)，保留DSP核、初始化和默认16次自适应预算。逐帧取差后再取min，禁止用两个整段min相减。

同一基线的可接受集合扩大，查询序列与最佳标签可以明显变化；零点在R(0)=1时天然合格，标签覆盖率提高不单独算贝叶斯收益。尚未证明新规则在全部任务上具有相同收敛效率。

## 验证结果

44项相关回归通过，包含旧绝对阈值、白板特例、逐帧反例、负基线/epsilon、缺帧与基线不可用、真实GP查询与确定性恢复。Python编译通过。

真实小样本Spatial00/demo4，104帧，12个结构化候选+1次贝叶斯查询，13条观测、3条合格，全部查询和标签独立审计通过，physics_steps=0。零点平均关节速度0.7422926673rad/s，绝对最小净空-4.3820379675mm，g=0；最佳候选来自本次贝叶斯查询，速度0.6170699974rad/s（降低约16.87%），绝对最小净空-3.5964443653mm，最差逐帧g=+0.1194167341mm，瓶颈源帧87。原始数据、语义上限与旧批量结果没有改写。这是单回合集成验证，非200条正式实验结论。

## 本地源数据地址

- 请求/配置：/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_relative_clearance_pilot_20261106/annotation_request.json
- 原始回合：/media/czl/sata/franka_my_code/openpi/data/libero_tasktol_joint_servo/20261101_full_v1/episodes/libero_spatial/00/demo_4
- 准备输入、整回合基线、逐帧标签：上述pilot run下libero_spatial/task_00/demo_4/{prepared_input.json,zero_baseline.json,tolerance_labels.json}
- 零点原始result：上述demo下zero_baselines/subtask_00/evaluations/*/trial.json
- 候选与GP状态：上述demo下subtask_00/{annotation.json,checkpoint.json,evaluations/*/trial.json}
- 独立审计：/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_relative_clearance_pilot_20261106/annotation_independent_final_audit.json
- 日志：/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_relative_clearance_pilot_20261106/annotation.log

## 代码入口

共享规则数学位于tasktol/tolerance/clearance_policy.py；逐帧净空采样沿用tasktol/tasks/evaluation/predicates/contact.py，由counterfactual/runner.py按需启用。label_franka_nominal_dsp.py保留默认绝对策略并接受显式相对策略，botorch_joint_search.py按显式constraint_metric建模。LIBERO入口annotate_libero_tolerance.py、tasktol/data/libero_annotation/{workflow,dsp,audit}.py冻结新协议与证据。旧输出目录身份不兼容时明确拒绝覆盖。


## 单回合完整DSP16重新测试（2026-11-06，已完成并通过独立审计）

用户明确重新测试同一条Spatial00/demo4，采用相同冻结语义表、每帧相对零基线净空、epsilon=1微米、原104帧输入；预算为12个结构化初始化+16次贝叶斯追加。保存独立目录，与原绝对5mm结果和13查询集成pilot均分开。沿用唯一FK/IK后端，零物理步；不启动其余199条或新物理rollout。19:26正常exit0，28条候选及104帧标签独立审计通过。28条均完整运动学可解，8条通过逐帧相对净空，20条因相对余量不足未入选。零点速度0.7422926673rad/s，最佳0.6063278405rad/s，下降18.3169%；最佳查询index20，g=+0.0102685035mm，瓶颈源帧87，绝对最小净空-3.765715593mm。新规则相对合格，不能解读为绝对无碰撞。前13条候选的坐标、运动学结果、速度和净空与先前集成pilot逐项完全一致。

本地源数据地址：`/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/libero_relative_clearance_spatial00_demo4_dsp16_20261106`，其中`annotation_request.json`为冻结请求、`launch.json`和`process_exit.json`为进程证据，`annotation.log`为日志，`libero_spatial/task_00/demo_4/`保存基线/每候选/标签；`annotation_independent_final_audit.json`已生成且complete=true；`retest_summary.json`和`task_completion.json`记录汇总与完成证据。

完整DSP16最终标签（单位度，顺序x-/x+/y-/y+/z-/z+）：APP=[0.0, 0.0, 30.0, 30.0, 0.0, 0.0]；EXEC=[0.0, 12.27484351834732, 15.0, 15.0, 15.0, 3.8458570360055626]。数值保留连续解，未取整扩张。

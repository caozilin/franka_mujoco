# 名义闭环候选打表

## 用途与入口

统一名义方案选择使用 `tasktol/simulation/nominal_plan_table.py`。任务提供稳定候选定义和按需生成目标轨迹的函数；正式公开执行入口 `run_counterfactual_trial` 对冷缓存候选进行稀疏纯运动学筛选，打表模块只缓存选择结果与验证摘要。没有新增候选专属执行循环。

当前覆盖18个有等价Rz方向选择的训练任务，旋钮排除。任务侧仅生成位置、姿态和夹爪参考；UI和离线入口均经过同一 `PresetTaskExecutor` 使用同一张表。躺下圆柱→白区继续使用原有两种抓取×两种放置的4候选定义及v5编号表。

候选范围由 `tasktol/tasks/planning/nominal_candidates.py` 定义：

| 任务组 | 每个抓放子任务的候选数 |
| --- | --- |
| 躺下圆柱→tray，普通／保持姿态 | 2个抓取方向；放置保持抓取姿态 |
| 躺下圆柱→白区／窄盒 | 2抓取×2放置＝4 |
| 竖直、躺下长方体→tray，普通／保持姿态 | 窄边的正反抓取；正方形截面保留两轴，共2或4 |
| 竖直长方体→白区 | 2或4抓取×4等价放置 |
| 躺下长方体→白区／窄盒 | 2或4抓取×2等价放置 |
| 扶圆柱瓶／扶长方体瓶 | 2固定抓取×2最终左右90°姿态＝4 |
| 擦白板 | 2抓取×2擦拭方向＝4 |
| 关闭把手锅盖 | 2抓取方向，放置保持抓取姿态 |
| 苹果→香蕉到tray | 苹果原逻辑；香蕉子任务2抓取×2放置＝4 |
| 黄红紫堆叠 | 两次抓放分别4抓取×4放置＝16 |
| 开盖→梨入锅→关盖 | 开关圆形盖保持朝向；梨子子任务2抓取方向 |

长任务逐子任务在实时边界生成候选、验证、选择。每个阶段使用独立候选ID，包含 `subtask_index`，各阶段分别缓存；没有跨阶段的指数级组合穷举。正式FK及物理入口均在边界调用同一规划方法。存储轨迹的replay直接使用完整记录，不附加新规划的子任务。

## 执行与验收

候选在应用语义扰动、裁剪停顿及最终释放终点后冻结。验证统一PRE/POST全0容差，固定仅速度损失（权重1），沿用调用方的迭代上限，关闭墙钟提前终止以保证结果与机器负载无关。名义轨迹没有容差释放，因此打表不区分UI／调用方选择的损失模式、速度权重、EMA权重或conditioning配置；正式任务执行仍使用调用方当前优化设置。默认20次迭代，H1。模型、关节／物体状态先克隆，验证不改变UI的实时场景，不进行MuJoCo物理步进。

四候选筛选默认 `kinematic_sampling_stride=2`：参考动作仍逐帧按原10Hz积分，但只在第0、2、4……帧求解／观察。首尾、阶段标签或夹爪切换前一帧、切换帧及后一帧强制保留。传入 `nominal_validation_options={"kinematic_sampling_stride": 1}` 可恢复逐帧验证；其他正整数可调整筛选间隔。正式UI执行和容差实验默认间隔1，控制频率不变。稀疏模式仅允许已准备的零容差名义FK候选，不能用于物理或带释放的正式轨迹。

速度差分使用两个实际采样点在原时间轴上的间隔，平均值按间隔时长加权，避免跳帧造成速度放大或不均匀采样偏差。加速度、jerk和mY也是稀疏观测估计，不与逐帧完整指标混用。记录中注明 `validation_domain`、`kinematic_metric_domain`、`sampled_frame_indices` 和 `solved_samples`。`trajectory_complete` 在此表示已完成全部计划采样并到达原轨迹终点，不证明跳过帧可行，也不检查采样点之间的插值碰撞。

覆盖全程的计划采样求解及原有采样点硬约束通过的候选进入排名，失败候选排除。绝对累计关节L2运动量定义为 `J = total_joint_travel_rad = Σ ||q_t-q_(t-1)||₂`，包含初始化姿态到第一次求解结果的运动，不除以总时长。当前选择同时考虑相对旋转，最小化：

`score = log(max(J, 1e-12) / 1 rad) + 0.10674311180193222 * (θ / 180°)^1.5`

θ为本子任务起始姿态→抓取及抓取→放置两段SO(3)最短旋转角之和，单位度，使用应用扰动和裁剪后的参考帧。抓取取最后一个抓取前开夹爪帧，放置取释放前最后一个闭夹爪帧。擦白板的第二段终点为最后一个闭夹爪的擦拭姿态。它描述末端目标姿态的直观旋转，不是逐帧角路程或关节累计量。每次选择恰好评估一个抓放子任务。

同样比例的J改进具有同样权衡；较大总角度的边际惩罚更强。严格同分按固定候选顺序取首项。平均关节速度继续记录用于诊断，不参与选择。采样点接触和自碰撞失败。最小桌面距离及≥5mm的采样标注资格独立记录；5mm不参与任务失败规则或联合评分。最终正式运行仍逐帧求解与判定。

`tasktol/simulation/nominal_plan_table.py` 的 `ROTATION_SCORE_POLICY` 统一配置weight、power、scale_deg和travel_floor_rad；配置进入缓存身份，改参生成独立新编号表。该配置适用于所有seed，运行时不逐seed拟合。标定用同一任务100个域随机化seed，比较p=1、1.5、2；保护seed 43、57、86、16、10、93，λ取最紧胜负上限的50%，保留每组原log运动量优势至少一半。然后选总旋转减少最多的函数，得到p=1.5。标定与泛化验证分开，详见 `rotation_penalty_protocol_zh.md`。

累计量是关节空间L2折线路程，单位rad；稀疏筛选统计采样点之间的关节增量，正式逐帧执行另行记录其完整分辨率累计量。控制器内部的逐步损失仍为原仅速度配置。本轮新增累计字段并修改四选一排序，原四个标准运动学指标、容差搜索目标和历史平均速度记录保持原定义。

所有候选失败时保存失败表，并返回 `PlanningInfeasibleError`。任务规划器的几何／CPU IK拒绝记录为 `planner_infeasible`，运动量、旋转和评分为null，继续验证剩余候选。后端异常继续报错。不回退到旧mY优先分支，也不利用部分轨迹的速度排名。扶瓶原有的任务专属逐帧验证循环已改为正式后端调用；显式候选只构建参考，由统一候选表执行验证。

缓存不保存可执行轨迹。命中后返回获胜编号，任务根据当前位姿实时生成该候选的目标轨迹，仅生成一次。冷缓存按需生成并验证四候选，再生成一次获胜参考。每次生成重新初始化同一seed的语义扰动，应用一次扰动／裁剪；相同初始化条件下目标确定性相同。容差搜索改变容差盒时继续使用同一名义动作方式；容差目标从本次已生成参考解析。

## 存储格式

默认目录：`analysis_results/nominal_plan_table/v5/<scene>/<robot>/seed_XXXXX/<identity_sha256>.json`。同一场景／任务、机器人、seed及域随机化开关直接复用编号，每条记录是格式化JSON。历史v1／v2／v3／v4保留，评分规则变化使用独立版本。100份v4观测核对原文件摘要、内容摘要及当前参考哈希后，只补充旋转摘要并重选为v5；不重新求解，不修改旧表，来源明确记录。

关键字段：

- `identity`：场景、任务、机器人、seed、`domain_randomization_enabled`、固定候选定义、`selection_metric`、`rotation_score_policy`和表版本；不含实时state。
- `candidates`：固定顺序的候选ID和抓取／放置索引，不含参考帧或扰动。
- `observations`：已完成的验证摘要，包含完整性、失败原因、`total_joint_travel_rad`、诊断平均速度、`grasp_rotation_deg`、`placement_rotation_deg`、`total_rotation_deg`、`selection_score`、最小距离、5mm采样资格、采样索引、目标摘要哈希；不含目标轨迹、关节轨迹或后端完整结果。失败候选累计量和评分为null，参考旋转可以记录但不参与排名。
- `selection_metric`：固定为 `log_joint_travel_plus_rotation`，缓存与正式结果元数据注明系数、所选累计量、总旋转及评分。
- `cache_payload`：明确为 `discrete_selection_and_validation_summaries_only`。
- `complete`、`selected_index`、`selected_candidate_id`：完成状态及获选方案；无合格方案时选择字段为null。
- `validation_settings`、`planning_conditions`、`backend_code_sha256`、`runtime_versions`、`uv_lock_sha256`：首次筛选条件与来源记录，用于审计，不参与缓存匹配。未完成筛选按原记录参数继续。
- `migration_provenance`：迁移记录的原表地址、文件摘要及实验来源。原验证摘要沿用其原始后端版本。
- `content_sha256`：语义内容校验。改变空白、缩进及JSON键顺序不影响校验；修改评估内容后拒绝作为旧缓存复用。

JSON写入使用原子替换，单条记录用文件锁保护，避免多进程重复打表或互相覆盖。每完成一个候选即保存，可恢复尚未完成的候选。已有记录完整时只加载获选编号，不再生成／验证其他候选，具体轨迹实时计算。

`TASKTOL_NOMINAL_PLAN_TABLE_ROOT` 可设置其他缓存根目录，适用于测试或独立实验。

## UI实时更新与复用

在该任务下更改seed、重置场景或开始执行时，UI先尝试同一后端的缓存只读模式。命中后直接在当前进程读取编号并生成实时目标，不克隆／序列化整个模型，不创建后台工作进程。关节角变化、物体微小沉降、物体移动、筛选预算和优化器配置变化均复用该编号。域随机化开启和关闭各存一份，UI和离线入口显式传递开关状态。

首次没有完整选择表时才由 `tasktol/teleop/nominal_preparation.py` 调度后台筛选，单进程隔离求解、模型和数据；仍调用共享PresetTaskExecutor及正式FK后端。UI显示Preparing nominal plan in background，继续轮询、渲染、处理重置和场景切换。准备期间暂停物理步进和控制计时，界面刷新继续进行。

缓存只读模式 `nominal_cache_only=True` 经共享执行器传给选择模块的 `cache_only=True`。完整JSON经原子替换发布，暖读取校验内容后直接返回，不获取筛选锁。缺失／部分表立即报告 `NominalChoiceNotCached`，既不开始求解，也不等待其他进程的筛选锁；调度器将此请求放入后台。完整失败表和损坏表继续通过 `poll()` 报告错误。暖请求也可以直接完成，不必等待先前后台旧请求结束。

冷准备期间点击执行会排队。本地或后台生成获胜目标后，UI通过PreparedTaskPlan接收本次参考与扰动，进入已有执行链，不重跑四选一、不重复扰动。PreparedTaskPlan仅是此次请求的内存快照；它检查当前状态以确保使用新位姿生成的目标。等待期间场景被编辑会重新生成所选编号的参考，磁盘编号缓存继续命中。重置、换seed或手动运动取消旧执行请求。关闭／切换场景终止本UI拥有的后台进程，候选检查点保留。

暖准备与重复重置性能记录见 `experiment_records/2026-10-11_nominal_plan_table/ui_warm_fast_path_zh.md`。

名义候选筛选采用固定迭代预算，UI物理执行仍沿用其当前实时设置。表记录的是指定采样间隔下的名义FK筛选结果；完整可执行性与物理抓取／放置继续由原正式执行判定。

## 缓存匹配条件

按用户指定的编号复用语义，缓存身份只包含：

- 场景、任务、机器人型号和seed。
- 域随机化开关。
- 固定顺序的候选ID／元数据、排序指标和表结构版本。

读取仍校验JSON语义内容摘要和候选／身份一致性；完整记录直接复用，未完整记录从已保存候选之后继续。仅修改JSON缩进不影响校验，修改结果内容会报错。实时状态、模型几何、代码／依赖版本、规划速度、筛选间隔和求解迭代上限均不使已有编号失效；要重选可使用独立缓存根目录。

已有编号表示原筛选状态下的选择，后续位姿变化时沿用动作方式；正式执行继续在当前状态下求解与判定。

每隔2帧的v2平均速度选择表及其v3按编号复用迁移记录作为历史保留，见 `experiment_records/2026-10-11_nominal_plan_table/choice_only_results_zh.md` 和 `state_free_cache_zh.md`。v4按累计量重新筛选并正式验收同一100个域随机化开启seed，结果见 `absolute_travel_results_zh.md`；当前v5联合旋转评分使用独立新表，记录见 `rotation_penalty_protocol_zh.md` 及 `rotation_penalty_results_zh.md`。

## 后续任务扩展

新增任务提供稳定候选ID、规划条件和按需生成函数，接入 `select_nominal_candidate`。选择函数只返回编号，任务再生成该编号的参考。候选数可以改变，存储与验证机制无需复制。长任务按独立子任务使用上述接口，UI首次遇到未缓存的后续阶段也在后台准备，暂停控制／物理计时，保持轮询和渲染。

仅对照实验使用 `CounterfactualTrialSpec.nominal_plan_selection_enabled=False`，恢复旧分支排序；验证依旧经过统一后端。正式入口默认启用上述18个训练任务打表。counterfactual缓存版本提升至64，旧容差实验原始记录保留，后续新旧策略数据应分别记录。原四项运动学指标及容差搜索目标保持原定义。

批量入口 `benchmark_nominal_candidate_expansion.py` 默认每任务seed 0、Panda、全开域随机化、10进程。`--tasks`选任务、`--seeds`选编号、`--seed-count 100`遍历前100 seed、`--workers`设1–10并行、`--robot`选机械臂、`--no-domain-randomization`关闭域随机化。每个任务／seed独立保存JSON，完整结果跳过；未完成候选表逐候选恢复。后端或实验配置变更时使用新的 `--output`，保持来源可复现。

例如：`uv run python benchmark_nominal_candidate_expansion.py --seed-count 100 --workers 10 --output analysis_results/nominal_expansion_first100_dr`。首轮小批量验证范围为18任务各seed 0，完整逐帧FK回放与稀疏候选筛选分开记录，详情见 `experiment_records/2026-10-11_nominal_plan_table/expansion_results_zh.md`。

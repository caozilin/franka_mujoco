# LIBERO 离线贝叶斯容差标注

正式入口为仓库根目录 `annotate_libero_tolerance.py`。复用当前
`label_franka_nominal_dsp.search_subtask` 与唯一公开执行后端
`run_counterfactual_trial`，不维护另一套搜索或执行循环。

## 范围

- 读取已审计的 1875 条成功名义轨迹索引；原始 HDF5、轨迹和 LeRobot 数据只读。
- 只编译原生机器人子树与有限 XY 桌面高度几何；不实例化完整 LIBERO 场景、任务物体或家具。
- 桌面高度、水平范围和语义路由从记录的 XML/状态数值中读取。语义路由读取物体位置，不将物体加入碰撞模型。
- 检查完整机器人碰撞几何（包括固定基座）、自碰撞和桌面净空；只执行 FK/IK，禁止 `mj_step`。
- 冻结原始 20 Hz 动作、手指状态、观测阶段和名义参考；没有策略推理、重新规划或任务成功谓词。

当前 DSP 协议为 PRE6 + POST6 联合连续搜索，结构化初始化后默认追加 16 次自适应查询；
按整段平均关节速度选择满足逐帧相对基线净空规则的最佳已观测解。
标签使用该解实际搜索到的连续上限，保留 `speed_best_feasible_search_caps_v1` 策略，不取整、不外扩、不按运动峰值裁剪。
输入语义表中的数值是各轴搜索上限：0 为严格轴，5/15/30°分别限定对应正负方向的连续搜索范围；输出为该范围内的最佳已观测解，不直接复制手工上限为标签。不同子任务即使mask相同，角度不同也按各自语义路由。旧二值mask字符串中的1保留30°含义。
ENG/DIS 标签为零。没有合格解时写 `no_feasible_label`，不生成伪标签。

## 小样本命令

在 `franka_mujoco` 仓库根目录，使用已有 LIBERO 环境读取 HDF5；入口自动将不可变 JSON 和机器人 XML
交给项目现有 BoTorch 环境运行 DSP，不安装或混用依赖：

```bash
VIRTUAL_ENV="$PWD/experiments/libero_closed_loop/.venv" uv run --active --no-sync python \
  annotate_libero_tolerance.py \
  --openpi-root /media/czl/sata/franka_my_code/openpi \
  --output /media/czl/sata/franka_my_code/openpi/analysis/libero_dsp_sample \
  --episode libero_spatial/00/demo_0 --workers 1
```

`--first-successful-per-task 5` 按原demo编号为40任务各选5条已审计成功轨迹，共200条；与 `--episode`、`--all` 互斥。
可重复 `--episode` 选样本；`--dry-run` 仅列源数据；`--preflight` 只跑前两个结构化探针、不产标签。
`--extra 2` 只适合验证集成路径，正式默认值为 16。`--workers` 控制并行 episode 数量。
全量必须显式传 `--all`，不会隐式开始。前台运行，Ctrl+C 会终止自己的搜索子进程。

## 输出与复现

每个 episode 下含 `prepared_input.json`、逐子任务搜索记录、原始 trial、`annotation_status.json`，
有合格解时另存 `tolerance_labels.json`（逐源帧、弧度、六向有序上限）。
冻结源数据、机器人 mesh、共享后端、DSP 代码和语义表的 SHA256。
源码或源数据改变时使用新的输出目录；已有查询不会被新协议覆盖。

汇总 `processing_complete` 表示搜索处理正常结束；`all_labeled` 才表示所有 episode 都有合格标签。
`no_feasible_label` 和基础设施 `adapter_error` 分开计数。
例如低桌面场景中固定机器人基座低于 5 mm 门限，会正常返回无合格标签；不会排除基座或放宽门限。

旧的逐轴收紧入口 `annotate_tolerance.py` / `annotate_custom_layouts.py` 和实现
`tasktol/counterfactual/search.py` 已移除。共享 I/O 位于 `tasktol/data/annotation_io.py`；历史实验记录保留。


## 当前净空协议：逐帧基线相对验收（v3）

c0_t为同一源帧的零容差FK/IK净空，req_t=min(5mm,c0_t)。候选按g=min_t(c_t-req_t)验收：完整运动学可行且g>=-epsilon。默认epsilon=1e-6m，使用--clearance-epsilon-m设置；不是毫米级物理放宽。原有负净空可以保留，协议不声称绝对不碰桌。

沿用逐子任务录制初始化，先生成覆盖所有源帧恰好一次的零基线；每个候选与其基线的初始化/帧/手指完全一致。zero_baseline.json记录全回合来源映射及各块基线。零点初始化复用基线result。零容差回放不能完整获得时，输出baseline_unavailable，不生成伪基线。

净空GP学习clearance_margin_m=g+epsilon，阈值0；minimum_clearance_m仍是真实绝对净空，不替换含义。每个完整查询同时保存所有帧净空，用于独立审计逐帧要求；不完整查询不填造g或速度。目标GP、运动学分类器及默认搜索预算不变。旧v2使用绝对5mm；不能把其summary/GP checkpoint当作新协议结果或直接续跑，需新的输出目录。

验证记录：/media/czl/sata/franka_my_code/franka_mujoco/experiment_records/2026-11-06_libero_baseline_relative_clearance/README.md。


### 官方Object的floor支撑面

Object任务使用LIBERO_Floor_Manipulation，来源XML仅有floor水平碰撞plane。没有桌面盒体时提取该唯一向上的水平plane，保留原高度与无限XY碰撞范围；MuJoCo plane的size仅为绘制范围，不误当作有限桌面边界。其他任务继续使用原桌面盒体的有限XY范围。不实例化完整任务场景或物体。


### 全零容差回放的阶段参考

整段回放的所有有效方向上限均为零时，仍使用同一RPY硬约束及雅可比，但硬参考始终为独立名义姿态；初始化、阶段切换和子任务切换不再把实际跟踪误差或上一命令的数值残差继承为转阶段偏置。实际关节状态仍作为初始构型，名义动作和目标不重写。

此策略按完整回放描述符一次确定，不由当前帧是否严格触发。有容差回放的ENG/DIS阶段及临时零宽区间继续保留原交接机制。结果显式记录zero_tolerance_nominal_reference和stage_handoff_policy。协议变更后的请求使用新输出目录和源码SHA，旧198条标签及原候选保留原位。


## 候选文件的静态元数据绑定

新写入的LIBERO候选默认不重复保存robot_xml、assets路径表及asset_sha256；三项静态字段通过libero.prepared_static_metadata_ref.v1引用本demo的prepared_input.json/metadata；其他候选专有元数据继续内嵌保存。绑定为suite/task_id/demo/episode_index及源文件SHA，不以单独的随机seed数字查找。引用路径相对trial，源demo目录整体移动后仍可读取；读取时校验SHA及身份，源缺失、变更、错配均明确报错，禁止静默使用当前全局模型。

label_franka_nominal_dsp.read和libero_annotation.source.read会自动还原相同的内存result结构，兼容旧内嵌记录；直接json.load只能看到引用。逐候选运动学指标、净空、状态、上限与耗时仍完整保存；不改优化器或搜索算法。prepared_input保留一份可复现的静态记录，不把所有模型凭空隐式化。当前冻结运行不会被迁移/压缩/重写，新存储格式从之后新请求生效，旧请求以原源码快照和SHA审计。

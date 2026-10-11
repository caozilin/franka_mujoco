# 名义四选一：累计关节运动量与相对旋转联合评分

## 标定条件

复用 `analysis_results/nominal_plan_absolute_first100_dr_stride2_20261011` 的100个seed、400个隔2帧零容差FK候选观测。所有域随机化开启，Panda，躺下圆柱→白色区域。历史表及后端原始结果不修改。通过共享任务执行器重新生成4组参考，逐一核对 `reference_sha256`，只提取姿态角度；标定阶段不重放候选，不调用物理步进。

抓取角为初始化Home到最后一个抓取前开夹爪帧的SO(3)最短旋转角；放置角为抓取姿态到释放前最后一个闭夹爪帧的SO(3)最短旋转角。总角度θ为两者之和，单位度。它不是关节累计量，也不是逐帧末端角路程。

## 函数与确定性调参

仅成功、完整求解候选进入排名，失败候选不使用部分轨迹指标。最小化：

`score = log(max(J, 1e-12) / 1 rad) + λ * (θ / 180°)^p`

J是包含初始运动的累计关节L2路程，rad。原平均速度指标保持诊断用途，不改变容差CBO的速度目标。对J取对数后，同样比例的运动量改进具有同样权衡，适用于不同路径长度；旋转惩罚单调递增。

保护实例为seed 43、57、86、16、10、93，即上轮两种前5排名的并集。seed63作为大角度换少量收益的反例，不属于保护集合。

候选幂指数固定枚举 `p ∈ {1, 1.5, 2}`。对每一个保护实例当前最优分支a及所有成功的更低角度替代b，计算：

`λ_limit(a,b) = log(J_b / J_a) / [(θ_a/180)^p - (θ_b/180)^p]`

每个p的λ取全部保护约束最小上限的50%。因此每个此类比较至少保留原log运动量收益的50%，不是紧贴胜负边界。角度更大的替代原本J也不优，不构成新增限制。

在这三个有安全余量的函数中，选择100个seed总旋转减少量最大的函数；相同时优先更低平均运动量增幅，再优先更小p。全流程固定排序，无随机抽样。

结果为 `p=1.5, λ=0.10674311180193222`。运行时所有seed使用同一个固定函数，没有逐seed拟合或硬编码获选编号。两项系数可在统一模块 `ROTATION_SCORE_POLICY` 修改，进入缓存身份以区分不同政策。

这100例用于有监督的偏好标定，不是独立泛化验证；保护实例是用户指定偏好，不作为性能提升证据。

## 存储、迁移与完整验证

标定数据、三个函数对比、安装记录：`analysis_results/nominal_rotation_calibration_20261011/`。

独立v5表：`analysis_results/nominal_plan_table/v5/`。复用原v4求解观测并补充已验证参考的旋转摘要及联合分数，保存原表来源、原验证后端哈希、新排序代码哈希。既不覆写v4，也不冒充新求解结果。缓存仍只保存编号和摘要，UI实时生成获选参考。

正式完整验证使用原 `benchmark_nominal_plan_table.py --count 100 --workers 10`，两个组均调用共享 `run_counterfactual_trial`：新旋转联合选择及旧mY策略对照。PRE/POST全0，所有域随机化开启，逐帧纯运动学求解，记录净空与5mm标注资格。结果写入 `analysis_results/nominal_plan_rotation_first100_dr_stride2_20261011/`，不覆盖累计量实验。

`verify_nominal_plan_table.py` 审计100个当前表的分数、编号及目标摘要，并验证共享执行器暖初始化不重放候选、不步进物理。该审计不等于真实GUI渲染或物理抓放测试。

运行命令：

```bash
uv run python tune_nominal_rotation_penalty.py --install
uv run python benchmark_nominal_plan_table.py --count 100 --workers 10
uv run python verify_nominal_plan_table.py
```

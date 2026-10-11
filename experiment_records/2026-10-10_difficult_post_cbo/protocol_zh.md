# 250个域随机化困难场景：统一POST普通CBO

冻结来源：`analysis_results/difficult_seed_screen_domain_randomized_kinematic_20261010_table_bounded_v59/`，10任务各25个已入选seed。不重新筛选，不改变物体状态或域随机化；PRE固定全0。

每例先以允许方向POST30°试跑，从POST六个正反累计释放峰值向上取整至5°倍数，不超过30°，建立5°网格。随后取0、上限盒、逐维独立最大和逐维独立零的角点，稳定去重。初始点之外最多再查询16个不同候选；网格耗尽即停止。30°峰值试跑单列成本，不消耗16次预算。全零始终评估，搜索阶段按原规定初始顺序反馈。

如果30°试跑未到POST（样本数0且POST有允许轴），不将未观测域当作零维网格；记录异常状态、全零结果，不虚构POST解。部分POST峰值保留完整性标签，不宣称其覆盖全部潜在释放方向。

普通搜索使用固定作者实现的Spearmint GP、可行分类器和标准约束EI：目标模型仅学习完整且合格轨迹速度。初始合格速度归一化基准冻结。无合格点时按原实现最大化可行概率。作者先验、burnin100、MCMC10不改；随机种子由master_seed20261010、实例、阶段、重复0确定。候选按六维数值字典序，同值取首项；逐次保存随机状态、超参数和观测，恢复不改变采样顺序。

正式共享纯运动学后端，physics_steps0，H1，仅速度损失、EMA释放0、IPOPT20次、10Hz。为后续四方法共用观测，桌面接触不提前截断纯FK求解；完整速度和净空保留在原始记录，但小于5mm仍不合格，不进入本轮普通速度GP。求解及其他原有硬约束失败仍终止，部分轨迹速度不作为完整指标。最终选择本预算中速度最小的合格POST，非全局最优声明。

不枚举真值，不搜索PRE。10个进程，每进程底层数值线程1。逐例核对源配置/轨迹哈希、域随机化元数据一致、PRE0、完整速度资格。运行中代码变化拒绝混用。运行时软件异常单列，不计机器人失败。

运行/恢复：`UV_CACHE_DIR=/tmp/franka_advice_uv_cache uv run python benchmark_difficult_post_cbo.py --workers 10 --additional-budget 16`。

输出：`analysis_results/difficult_post_cbo_extra16_domain_randomized_kinematic_20261010/`。包含manifest、cases下配置/initial_design/trials/search/post_selection、summary/progress/completion。无合格POST时明确存null，不自动回退到失败的盒子。

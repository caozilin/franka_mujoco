# POST先行与确定性角点初始化

范围：此前固定POST30的PRE完整网格无合格点的33例，名单读取`analysis_results/paper_cbo_20261008/analysis.json`。包含躺下圆柱白区自定义01、29个随机seed，以及圆柱窄盒seed34/36/63。本轮只验证POST初始点，PRE六方向全部固定0，不追加未指定的后续BO预算，也不做完整联合枚举。

阶段顺序统一为POST→PRE。共享阶段配置支持之后在选定POST盒固定时标注PRE；本轮不运行PRE。历史PRE30/POST30的起点不复用为这次POST30观测。

每例顺序：

1. PRE0，POST所有任务声明允许的正反方向上限30°，执行一次完整任务并记录POST六维最大累计释放峰值；即使失败也保存已观测峰值和阶段采样数量。
2. 每方向向上取整5°倍数，再截到30°。数值残差距0或5°倍数不超过1e-5°先吸附，保留原始未吸附峰值。任何上限都不能超过30°，禁用轴固定0。
3. 执行全零容差盒。
4. 执行向上取整后的全上限盒。
5. 按`Rx−, Rx+, Ry−, Ry+, Rz−, Rz+`顺序，逐有效方向取最大、其他方向0。
6. 同一顺序，逐有效方向取0、其他方向最大。

k按六维正反方向计。理论初始请求数2+2k，按首次出现去重；k=0/1/2/3/4/5/6时唯一盒数为1/2/4/8/10/12/14。30°试跑额外计1次，与初始角点单独保存，保证30°之后立即验证0盒，即使上限恰为30°也按该顺序再测一次。

采用已有`run_trial`及UI同一正式后端：Panda、实时名义系、H=1、仅速度损失、EMA释放权重0、Ipopt20迭代、无墙钟实时截断。物理执行只因实际接触失败；容差标注的完整轨迹最终另检查5mm净空。求解器拒绝直接任务失败，部分轨迹的速度不作为合格运动学指标。完整原始速度与净空仍保存在后端摘要中。

10进程并行不同实例，单实例按上述顺序串行，单进程数值线程1。每次结果立即原子保存；配置、布局、执行代码、名单哈希不同则拒绝混用。原始33例旧结果不覆盖。

输出：`analysis_results/post_first_corners_5deg_20261009/`。每例`base_config.json`、`initial_design.json`、`trials/*.json`、`summary.json`；根目录`manifest.json`、`summary.json`、`report_zh.md`、`completion.json`。没有合格初始点仅表示该初始设计未找到，不作为整个PRE/POST域不可达证明。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 uv run --no-sync python benchmark_stage_tolerance_corners.py --workers 10
```

共享CBO搜索器新增显式初始盒入口`initial_caps`：可以传入这组去重角点，实际数量替代随机4点；归一化锚点来自整组共同合格初始观测，之后冻结。该入口检查断点初始设计一致性。历史随机初始化的实验仍保持原行为，用于复现旧记录。

# 普通连续CBO对照：同一60例，初始点外16步

针对已完成连续T1的净空贴近5mm现象，使用已有普通CBO（A）的二模型：合格速度GP＋最终成功/失败GP分类器，CEI=`EI(V)P(S)`；不是无约束EI，不给失败点伪造大速度。所有失败进入二元标签，失败速度和连续净空不进入模型。只有真实合格轨迹可作为incumbent。

使用`analysis_results/continuous_t1_60_extra16_20261013/`原60例，不重新选seed。固定相同POST、峰值最大盒、初始化、搜索随机种子、作者核/先验/warp/MCMC、冻结速度归一化和连续选点器（1024 Sobol、8个L-BFGS-B重启）。初始点外16次，不允许读取T1自适应观测或超参数作先验。原T1代码与数据保持不变；新普通CBO只复用连续坐标/选点纯函数，使用原普通CBO的数据语义。

后端仍走`observe_continuous -> run_trial -> 正式统一后端`，5mm依旧用于真实验收，原始距离可以记录并用于事后分析，但采集函数不读距离或失败速度。稳定浮点键、模型RNG与逐次断点、完整速度/净空审计沿用之前规则。旧共同初始raw引用原摘要，新的查询输出另一个目录。

在初始＋额外0/4/8/12/16步比较真实合格最好速度、查询失败数量、模型/选点耗时；同时统计所选轨迹最小净空在5～5.01mm、5～5.1mm和5～6mm的数量。阈值用于结果描述，不改变验收和模型。

该对照同时去掉T1的连续净空模型和失败速度利用，评价最普通CBO是否也会贴边；若需要独立定位净空模型的贡献，仍需要固定目标观测策略的另一组对照。贴边不等于查询距离错误；先核对真实几何距离与最终接受条件。

十路按seed并行，数值单线程，不自动关机。保持此前用户自行运行的方式；输出`analysis_results/continuous_cbo_60_extra16_20261013/`，结果为`comparison.json`。相同命令支持续跑，`--prepare-only`仅校验。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run python benchmark_continuous_cbo_60.py --workers 10 --additional-budget 16
```

# 直接预测J与T1：原60例配对验证

## 目标与对照

按用户要求，在原连续T1实验的全部60个seed上比较直接预测J的版本与T1。复用已实现并完成10例验证的`ContinuousJointT1Search`，不增加另一套执行后端或独立V/R预测模型。

本项目保存的是越小越好的代价：

`J = V / V_ref + 0.03 * R_SO3 / 30deg`。

若论文使用最大化效用，令效用为`-J`，选点排序等价。V_ref为共同初始中第一个完整正速度观测，拟合前固定；通常是PRE=0、POST固定的轨迹速度。R_SO3为完整闭环运动学轨迹中，各语义阶段相对其运输参考的真实旋转角峰值之和；不是容差盒上限或各坐标峰值的累加。

两组保持求解完整可解分类器、连续桌面净空GP、完整净空失败的目标观测利用、作者GP核/先验/warping/MCMC与连续采集优化器一致：

- T1主动搜索速度，最终从其已观测合格点中按最小J后处理选择。
- T2目标GP直接拟合J，以最佳合格J为EI incumbent，使用原T1的约束概率。

主要比较T2与T1后处理的J，另报告T1原速度选点的J以区分改变选点标准和改变采样过程的收益。成功与桌面净空≥5mm仍是硬条件；完整净空失败可以训练目标GP，但不能成为最终标签。

## 配对设置

来源：`analysis_results/continuous_t1_60_extra16_20261013`，10任务，每任务6个seed。

保留各case的POST、场景域随机化状态、名义分支和搜索seed。PRE域按原30°轨迹的原始方向释放峰值，≤30°，不取整。T1与T2都在这一相同新域重新搜索，不读取历史自适应点。共同初始为0、最大盒、逐维最大其余0、逐维0其余最大，去重；每组额外16次采样，不含初始点。

10路按case并行，数值库单线程；每case的两组共享精确浮点坐标oracle缓存，各自独立检查点。逻辑查询预算不因缓存命中减少。正式接口仍为`run_trial -> run_counterfactual_trial`纯运动学分支，10Hz、EMA0、IPOPT20。未新增physics loop，不关机。

全部60例包含此前用于固定lambda的10例，也包含此前10例小验证；汇总时额外报告排除10例lambda标定后的50例，不能把全部60例都称为独立留出集。单个case使用同一固定搜索seed，本实验不估计跨搜索随机种子的稳定性，也没有完整真值。

## 输出与判据

输出：`analysis_results/joint_t1_fifth_all60_extra16_20261013`。

保留manifest/环境/代码指纹、共同初始、每步模型和RNG检查点、选点诊断、原始正式后端数据与SHA、逐case选择与report、summary/completion。报告额外0/4/8/12/16步的最佳可行J、配对J改善、胜平负、速度/释放变化、失败查询和模型计算耗时。

严格胜平负沿用脚本的J相对改善百分比1e-9阈值；同时使用0.001%和0.01%报告实用等效结果，避免以浮点级差异判断值得部署。时间需区分模型计算、真实反馈和共享缓存开销，整批墙钟不是两组独立墙钟。结论优先参考同预算T2对T1后处理的J，而不是仅参考对T1速度选点的改善。

复现/恢复命令（不改参数与冻结代码）：

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/snap/astral-uv/current/bin/uv run python benchmark_joint_t1_small.py \
  --cohort all60 --workers 10 \
  --output analysis_results/joint_t1_fifth_all60_extra16_20261013
```

运行前通过17项相关测试，覆盖目标J/梯度、连续域、SO(3)度量、断点一致性和T1默认目标回归。

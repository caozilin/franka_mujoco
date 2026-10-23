# 扶圆柱瓶seed 7：DSP完整初始化复测

只改变初始化：原精简10点恢复为四组端点设计稳定去重后的24点。
POST全30/PRE设计、POST全0/PRE设计、PRE全0/POST设计、PRE全30/POST设计。
输入只取原完整初始化的时间顺序前缀，不纳入任何历史自适应点。
重新创建DSP及基于24点的固定归一化，沿用同一算法seed、全0～30°连续域、
Matérn5/2维度缩放先验、三模型、Sobol1024、8重启及100步上限。
初始化外额外32次；报告0/8/16/32前缀。对照为精简DSP32和精简T1额外16次。
额外14个初始化评估是新增成本，不作为同总评估预算比较。

沿用上一轮冻结Groove后端和域随机化名义状态，当前主工作区L2修改不改动。
只调用benchmark_literature_botorch.run_case→benchmark_botorch_joint.run_case，
共享正式counterfactual运动学执行链，不复制执行循环。
24个历史初始点和T1控制最佳点全部先独立重放核验。
原完整初始化档案的后端指纹早于上一轮冻结版本；场景spec及名义状态必须相同，
全部24点须在本轮冻结后端重放结果等价后才允许开始自适应采样。
5mm验收不变，完整净空违规轨迹仍提供V和距离观测。
历史最佳点仅核验、不入训练；所有原始反馈/源码/来源摘要冻结，每次查询保存检查点。
最终标签取同一最佳轨迹实际PRE/POST释放峰值，不以搜索上限替代。

执行目录：`/home/czl/.codex/worktrees/dsp-budget-frozen/franka_mujoco`。
该目录导入冻结模块，使用runpy运行主工作区新增调度脚本，旧源码不改动：

```bash
UV_CACHE_DIR=/tmp/franka_joint_pre_post_uv_cache MUJOCO_GL=egl uv run --no-sync python -u -c "import runpy; runpy.run_path('/media/czl/sata/franka_my_code/franka_mujoco/benchmark_dsp_full_initialization.py', run_name='__main__')"
```

输出：`analysis_results/dsp_full_initial_bottle7_extra32_20261023/`。
不提交、不关机、不覆盖历史记录。

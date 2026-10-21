# 最佳已观测J起点的逐方向30°拓展

验证原60个seed：从T1与直接预测J的T2已采样点中，取每seed最低可行J点；保持其他PRE容差和POST不变，每次只将任务允许的一个有符号PRE方向放到30°。包括初始全30°轨迹在该方向释放为0的情况，不拓展任务语义严格锁定的轴。不串行累计拓展，不额外进行BO，不改控制器目标或后端。

J、V_ref和lambda全部沿用源实验：`J=V/V_ref+0.03*R_SO3/30deg`，越低越好。V_ref不因拓展后轨迹改变。先重新执行每个起点，要求成功、完整、速度、真实释放角、净空和J精确复现，然后独立执行各方向拓展。使用原共享`observe -> run_trial -> run_counterfactual_trial`纯运动学正式后端，10Hz、EMA0、IPOPT20、域随机化/名义分支保持一致，5mm仍为标注硬约束。

每个拓展记录成功/失败、完整轨迹V/R/J、净空、原始数据SHA和实际6方向释放峰值。完整净空失败的J可以作为观测记录，但只统计完整成功的点是否改善J；部分轨迹没有完整J。单方向拓展未改善不能排除联合拓展或30°以内其他取值的改善。

实际释放超过原全30°测得峰值，使用0.001°角度阈值。原60例中4例的全30°探针未完整结束，其峰值只是前缀；单独记录这一范围，不当作完整轨迹域界的证据。报告超峰值的完整成功实例，以及其中确实改善J的比例。

源数据：`analysis_results/joint_t1_fifth_all60_extra16_20261013`。
新输出：`analysis_results/joint_best_single30_60_20261013`。

10路按seed并行，逐点保存原始数据和progress，完成case不重跑；相同配置可断点恢复。完成后复用检查点的运行不重写首次运行时间。不覆盖源60例结果，不关机。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/snap/astral-uv/current/bin/uv run python benchmark_joint_single30.py --workers 10
```

整理结果使用anti-defensive-writing技能，区分真实J改善、净空失败的未合格观测、以及原峰值仅为前缀的证据范围。

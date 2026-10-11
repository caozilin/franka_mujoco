# 躺下圆柱→白区：前100seed名义闭环四候选实验

范围：Panda，seed0–99，全部开启域随机化，episode/environment/semantic seed一致。初始化白区完整位于实际平移后的桌面内，沿用15mm桌边留量。

每例生成两抓取方向×两对称放置方向的4个候选，应用本次语义扰动后冻结。在统一正式FK后端下，PRE/POST均全0、仅速度损失、EMA释放0、H1、IPOPT20次迭代且无墙钟提前终止，验证完整轨迹及原有接触／自碰撞硬约束。速度指标为全程10Hz相邻求解关节位置差L2范数除以0.1s的均值。

选择完整可执行候选中速度最小者；最小桌面距离及5mm标注资格分别记录。四者全失败则返回明确失败并保留记录。打表验证和正式执行复用相同冻结动作，后续容差搜索沿用此名义方案。

对照：同样初始化和正式后端参数下，关闭名义候选打表，运行旧mY优先分支选择策略。分别保存完整原始结果；比较完整可执行率、5mm标注合格率、共同成功实例速度变化以及耗时。运行时软件异常单列，不计任务失败。

10个进程按seed并行，每seed内4候选依次执行，共400次候选评估；另有100次获选轨迹复核和100次旧策略对照。已完成的候选和实验结果可恢复。

实验输出：`analysis_results/nominal_plan_table_cylinder_lying_first100_dr_20261011/`，包含manifest、各seed的selected/legacy/summary、总summary及completion。

共享缓存：`analysis_results/nominal_plan_table/v1/Geometry_Region_-_Lying_Cylinder/panda/seed_XXXXX/<hash>.json`。UI首次查询自动新增，后续相同状态／配置自动读取。

运行／恢复：`UV_CACHE_DIR=/tmp/franka_advice_uv_cache uv run python benchmark_nominal_plan_table.py --count 100 --workers 10`。Snap启动器受沙箱限制时，使用同一安装的 `/snap/astral-uv/current/bin/uv run`，仍遵循项目锁文件。

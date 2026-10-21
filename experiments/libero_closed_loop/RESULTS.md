# LIBERO 原生闭环迁移验证 · 2026-10-20

> 后续初始化对齐修复与对照见 [最新报告](/media/czl/sata/franka_my_code/openpi/experiments/libero_tasktol_compat/results/alignment_report_v1/RESULTS.md)。本文保留修复前批次；源码指纹一致性为当时验证结果，不代表当前修改后的源文件。

执行链：独立名义目标 → 原有 TaskTol/IPOPT → 绝对关节目标 → 原生 JOINT_POSITION 输入编码 → LIBERO env.step → 原生观测与成功判定。

原 TaskTol preset_runtime.py 已恢复。当前 LIBERO 路径没有自定义物理循环、额外速度前馈、重力补偿或手工力矩写入。原生关节控制器的算法、夹爪和步进流程保持原实现；其动作输出缩放配置为各关节跨度，保证绝对 IPOPT 目标可无截断编码。正式批次保持原生默认 kp=50、阻尼比 1。

| 批次 | 任务成功 | 录制帧 / IPOPT 调用 | 原生 env.step 调用 |
|---|---:|---:|---:|
| native_nominal40 | 33/40 | 6444 / 6444 | 6441 |
| native_tolerance5_four | 4/4 | 668 / 668 | 668 |

验证检查：537/537 通过。失败轨迹保留用于诊断，不计入成功示范。

5° 是显式诊断边界，用于验证阶段容差接口，未经过数值容差搜索，不是真值或预测精度评估。ENG/DIS 以及无标注区间维持 000。阶段边界沿用源代表示范的冻结标注，尚未重新视觉标注 IPOPT 实际接触事件。

名义输入来自已处理示范机器人状态与原始 OSC 动作离线解码后冻结的目标序列。执行时不调用 OSC，不把实际 FK 反馈重新写回独立名义分支。零旋转命令的初始保持方向以首个 FK 近似；源示范没有保存全部控制器内部变量，因此不宣称逐帧还原原始控制器历史。

本次是示范参考驱动的 IPOPT 执行闭环，未连接训练模型服务器。客户端代码位于 tasktol/benchmark/libero.py；可复用的单步接口位于 tasktol/simulation/libero.py。

## 默认配置下失败的名义示范

| 任务集 / task_id | 任务 | 分类 | 日志 |
|---|---|---|---|
| libero_spatial / 4 | pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate | optimizer_rejected | [report](results/native_nominal40/libero_spatial/04/report.json) |
| libero_spatial / 7 | pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate | task_failed_after_execution | [report](results/native_nominal40/libero_spatial/07/report.json) |
| libero_goal / 2 | put_the_wine_bottle_on_top_of_the_cabinet | optimizer_rejected | [report](results/native_nominal40/libero_goal/02/report.json) |
| libero_goal / 5 | push_the_plate_to_the_front_of_the_stove | task_failed_after_execution | [report](results/native_nominal40/libero_goal/05/report.json) |
| libero_10 / 0 | LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket | task_failed_after_execution | [report](results/native_nominal40/libero_10/00/report.json) |
| libero_10 / 5 | STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy | task_failed_after_execution | [report](results/native_nominal40/libero_10/05/report.json) |
| libero_10 / 8 | KITCHEN_SCENE8_put_both_moka_pots_on_the_stove | optimizer_rejected | [report](results/native_nominal40/libero_10/08/report.json) |

## 验证范围

原 TaskTol 环境回归：37 passed、1 skipped（跳过锁定 3.2.3 的 LIBERO 集成项）；LIBERO 隔离环境原生集成：1 passed、1 deselected。集成检查包括原生步进调用次数、关节目标一致性、工具坐标、20Hz 时序、单侧容差、ENG 门控及关闭容差后的任务清理。

MuJoCo 3.2.3、robosuite 1.4.1、cyipopt 1.7.0。资产直接引用原 openpi/third_party/libero 路径。全部轨迹、逐帧求解日志、初始/终止 PNG 和主视角 20Hz MP4 位于 results/native_*。旧 400 个 OSC 视频与冻结 mask 均未覆盖。

[逐任务视频报告](report.html) · [机器可读汇总](summary.json) · [完整验证记录](validation.json)

追加留存：44 条轨迹共 546 张主视角过程 PNG，见 process_images_manifest.json；源码指纹 308/308 一致，五个原生 robosuite 控制/执行源文件与原 LIBERO 环境逐字节一致，见 native_source_provenance.json。

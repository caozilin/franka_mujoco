# 执行中发现的范围限制

原75例续跑已经完成。12个补充历史实例中，8个单子任务仍按预定协议执行。4个长任务实例单独记录为后端配置错误，不作不可行轨迹标签，不进入搜索质量统计。

原因：长任务规划器先生成第一段，后续段依赖前一段完成后调用`plan_next_subtask`；当前counterfactual纯FK分支使用首段固定帧列表，解析得到1个子任务。传入历史任务的2或3套容差时，正式后端返回`runner_error:ValueError`：`Kinematic tolerance bounds must contain exactly one entry per subtask: got 3, expected 1`（苹果为2对1）。随后原实验适配器读取缺失释放字段而暴露KeyError。

本轮不为长任务复制执行循环，也不将首段假称完整任务。这4例保留原错误probe记录。6维预算只是已实现并单元测试的配置规则，尚无本轮有效6维实证。

恢复整理入口：`UV_CACHE_DIR=/tmp/franka_advice_uv_cache uv run --no-sync python finalize_dimension_budget.py`。它要求其他8例全部搜索完成，仅识别上述明确的分段任务错误，任何其他错误仍拒绝继续。恢复操作、原manifest哈希和排除列表保存在`recovery.json`。原协议、源75例、已有搜索检查点均不改写。

本轮有效验证范围因此为75+8=83例，其中大补充网格按协议只比较查询预算内的速度改善，≤256点者才另收集穷举参考。

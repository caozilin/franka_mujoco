# 三个主要二维释放实例的历史搜索可视化

实例：圆柱→窄盒 seed 40、躺下圆柱→白区 seed 32、扶圆柱瓶 seed 4。

来源：`analysis_results/sequential_continuous_t1_60_extra16_20261019`。
固定原先行 POST 搜索结果，展示 PRE 的 Rx＋与 Ry−两个方向，坐标是选择的容差上限，单位度。
其他 PRE 方向固定在最终最优点；点击历史点时随该点的隐藏坐标变化。
全部真实四维观测投影显示；不在当前切片的点为空心。初始化不计入额外搜索编号。

仅按原始 ask/tell 顺序重建各轮 T1 模型，不运行机器人，不增加观测，不使用枚举点。
逐点候选、采集函数、反馈、最终超参数/RNG/归一化和诊断必须与历史检查点精确一致。
最后一个点后的模型为明确标记的全部观测重新拟合，而非历史选点模型。

曲面是速度预测；辅助图是运动学完整可解概率与最小桌面净空预测。
求解未完成的点不赋予速度、不绘入三维图，仍保留在编号按钮和求解成败图中。
这些图不是完整枚举真值图。

历史搜索实现、实验协议、来源清单和原始轨迹哈希必须匹配。当前整仓后端哈希允许因无关后续修改不同，差异写入 `data.json/context_audit`；本操作不执行后端。

生成命令使用 `uv run python visualize_pre_bo_replay.py --case <case> --output <output> --main 1 2`。
每例输出位于 `analysis_results/pre_bo_replay_{narrow40,lying32,bottle4}_20261020`，包含 `data.json`、`provenance.json` 和 `pre-bo-replay.html`。

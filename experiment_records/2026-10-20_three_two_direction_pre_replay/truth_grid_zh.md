# 3°实测网格对照

对圆柱→窄盒 seed 40、躺下圆柱→白区 seed 32、扶圆柱瓶 seed 4，固定各自先行 POST 搜索结果与原 PRE 最优点的隐藏容差坐标，枚举 Rx＋、Ry−的 0、3、…、30°，每例121点，共363点，10个工作进程。

使用 `benchmark_custom_pre_truth_grid.py --source analysis_results/sequential_continuous_t1_60_extra16_20261019 --output analysis_results/three_two_direction_pre_truth_3deg_20261020 --workers 10`，重复指定 `--case-plot CASE=PLOT_DIRECTORY` 选择上述三个已审核的历史模型。

执行复用统一正式后端及既有 `benchmark_selected_pre_surface` 调度和评估器。每个工作进程按来源初始化场景，名义轨迹与场景哈希必须精确匹配。运行时后端哈希固定，历史模型、原搜索和反馈哈希保持不变。

原最后26观测的模型被冻结；3°坐标均在原缓存预测网格上精确取值，不重新拟合，不把枚举数据加入原模型。原历史中完全相同的容差盒可复用并核查原始轨迹哈希。

实测速度仅取完整求解轨迹；最终最优对比仅纳入原验收合格点（包括5mm净空）。图中求解失败位置不赋速度，插值网格不跨越失败角点。

左右曲面共用速度差范围与旋转视角，左侧为冻结GP，右侧为实测点的分片线性连接，非连续全局真值。
所有历史BO点在左侧是四维观测的二维投影，未必位于当前固定隐藏坐标的切片。
该实验不枚举其他PRE方向，也不重新搜索POST，故不证明四维或十二维全局最优。

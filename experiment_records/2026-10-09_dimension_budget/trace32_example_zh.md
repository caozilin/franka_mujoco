# 32次后仍未精确命中的实例

案例为球到tray自定义布局02：场景seed=0、BO采样seed=1487551427，普通BO（A）第2次重复（文件a_001）。它不是随机初始化队列中的seed2。原实验本例预算为26，本次从原26查询检查点原样续至32，模型、随机流、归一化和固定POST不变。追加6次查询全部读取已有正式纯FK结果，新后端调用0；不更改原实验命中率。

完整逐点表、净空、原始速度、当时最好合格速度和最优差距：
[32次完整过程](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/cbo_trace32_inspection_20261009/geometry_plate_ball/layout_02/a_001/report_zh.md)。
机器记录为同目录`trace.json`、`search.json`与`manifest.json`；保留完整GP诊断与超参数/RNG状态。

## 探测与初始化

固定POST六方向上限[0,30,5,5,30,5]°，顺序Rx−、Rx+、Ry−、Ry+、Rz−、Rz+。

先行PRE全30°探测完整且合格：速度0.167751862299 rad/s，最小桌面净空8.449009 mm。实测六向累计释放峰值[14.8380592730,0.1433936413,0,12.8845997426,0,24.7882204647]°；向上5°取整后的PRE最大盒为[15,5,0,15,0,25]°。全30°探测另计，不在32次查询内，也不作为缩小盒内GP训练点。

该PRE盒共192个组合，穷举192/192合格；4个有效维度，去重10个初始点。第1次0盒速度0.185057145203；第2次最大盒速度0.167755948596，已经距网格最优仅0.0451287553%。3–10次为逐维最大/逐维0角点。

固定归一化由这10个共同初始合格速度得到：均值0.176542186992，尺度0.006682751449 rad/s，全程保持不变。

## 预算结束

第11–31次均未超过第2次的incumbent。第32次[15,0,0,5,0,25]°给出0.167694928293 rad/s，达到新的已观察最好值，仍高于穷举最优0.0087378902%。

穷举最优为[15,5,0,5,0,25]°，速度0.167680276575 rad/s，净空8.728794 mm。最终差值0.000014651719 rad/s；已满足1%以内，但没有精确命中。

## 末次采样前的模型证据

| 候选 | 预测可行概率 | 预测速度均值rad/s | 预测标准差rad/s | EI rad/s | CEI（模型标准化尺度） | 采集排序 |
|---|---:|---:|---:|---:|---:|---:|
| 最终实际选择[15,0,0,5,0,25] | 1 | 0.168118191674 | 0.000114541871 | 3.28573125e-9 | 4.91673419e-7 | 1 |
| 真值最优[15,5,0,5,0,25] | 1 | 0.168135101129 | 0.000107442013 | 1.20721178e-9 | 1.80645920e-7 | 2 |

两点可行概率都为1，末次的区别来自目标GP。真实最优点被预测为速度更高且不确定性更低，EI因此较低；在31个已观察点后，它排第2，32次预算只允许再查询第1名。它是一次很小的目标模型排序误差，并非碰撞/净空导致漏解，也不代表没有找到足够好的速度解。第33次续跑结果见下节。

## 从32次继续：第33次精确命中

在POST、采样seed、归一化、模型超参数及随机状态保持原样的条件下，下一次普通CEI采样即选择[15,5,0,5,0,25]°：第33次完整且合格，速度0.16768027657451384 rad/s、净空8.728793600846 mm，与192点穷举最优一致。共33次PRE查询，包含10个初始点及23次BO查询；另计PRE30°探测一次。相对32预算新增1次查询、新正式后端调用0。

这给出了该实例该随机序列的实际首次命中次数33。该网格有192个不同候选，全部查询构成找出其网格最优的确定上限；33不是其他任务或seed的保证。

本次采用首命中诊断：每次仅续一个普通ask/tell，再用已有真值做事后判断，命中即结束。真值不进入GP、可行分类器或采集排序，原32观测及归一化已逐字段验证。此停止条件是实验诊断，正式搜索部署仍不能假定已知网格最优。

机器结果：[result.json](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/cbo_first_hit_inspection_20261009/geometry_plate_ball/layout_02/a_001/result.json)。完整33查询及净空：[report_zh.md](/media/czl/sata/franka_my_code/franka_mujoco/analysis_results/cbo_first_hit_inspection_20261009/geometry_plate_ball/layout_02/a_001/through_033/report_zh.md)。

复现：`UV_CACHE_DIR=/tmp/franka_advice_uv_cache OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-sync python continue_cbo_until_hit.py`。原32次输出保持不变；新目录保存输入哈希、查询上限、33次模型/RNG检查点及首次命中结果。

## 核对的其他随机seed

为了严格区分原预算未命中与32次未命中，本次也续跑了躺圆柱白区seed56/A重复2，以及圆柱窄盒seed29/B重复0、2：这些原预算未命中的记录，在32次以内均精确命中。seed56在第18次命中[25,0,30,0,0,0]°。它们的完整过程同样保存在`analysis_results/cbo_trace32_inspection_20261009/`，没有用未穷举的球随机seed35/96判断“未命中全局最优”。

## 复现

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uv run --no-sync python inspect_cbo_trace32.py \
  --checkpoint analysis_results/dimension_budget_kinematic_20261009/continuation/geometry_plate_ball/layout_02/a_001.json \
  --case-root analysis_results/post_then_pre_clearance_kinematic_20261009/cases/geometry_plate_ball/layout_02 \
  --output analysis_results/cbo_trace32_inspection_20261009/geometry_plate_ball/layout_02/a_001
```

检查点源文件和raw trial哈希、实际POST、初始归一化及前26观测逐字段检查通过。相关22项测试通过，其中新增测试验证缓存续跑、原检查点保持不变，以及全网格真值只在搜索结束后读取。compileall及git diff --check通过。

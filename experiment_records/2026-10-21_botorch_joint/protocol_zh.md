# BoTorch 三模型全域联合搜索适配

## 目的与边界

改用官方 BoTorch/GPyTorch 模型拟合、自动微分和采集函数优化，检查相对旧 T1 的计算开销与结果。
这是新方法，不是 Spearmint T1 的数值等价加速实现，暂不替换正式默认方案。
旧代码与数据基线提交为 `57f93160`。历史实验、旧依赖锁校验值均不修改。

## 模型与采样

- 连续 PRE6+POST6；任务允许方向各为 [0°,30°]，禁用方向固定0°。不按实际峰值缩小搜索域，不使用信赖域。
- 速度和最小桌面净空分别用精确 GP；保留完整求解但不足5mm点的速度和距离；不完整点不用于这两个模型。
- 完整可解性用 Bernoulli/probit 变分 GP 分类；全部已搜索点训练；全部训练输入作为固定诱导点。
- 三模型独立，常数均值、ARD Matérn5/2核与输出尺度；长度尺度 Gamma(3,6)、输出方差 Gamma(2,0.15) 先验。
- 速度、净空采用固定的初始数据归一化。速度锚点只取初始合格点；净空锚点取全部初始完整轨迹，标准差下限1mm。
- 速度/净空观测的标准化噪声方差固定1e-6。用官方边际似然/ELBO优化（最多100迭代），不做旧T1的10组超参数MCMC积分，不做输入变形。
- 每次从固定先验重新拟合，以避免变长变分状态迁移造成隐式变化；每轮独立固定随机种子。相同版本、硬件与线程配置下重复及断点恢复具有相同采样顺序。
- 用标准独立模型 CEI：EI_min(速度) × P(完整可解) × P(净空≥5mm)，在log域计算。无合格点时只优化可行概率。
- 1024个扰乱Sobol全域候选、8个起点，官方 `optimize_acqf` 做连续L-BFGS-B（最多100迭代）。保留最好的未观测筛选点；剔除与历史点单位盒距离≤1e-8的重复点。优化警告记录但不隐瞒；非有限值直接报错。
- 最终仅在完整、其他验收通过、净空≥5mm的历史点内选最小整段绝对关节速度。训练标签仍为该轨迹的实际有向最大累积释放量。

## 公平性与执行链

从已完成的60例共同缩减初始化导入相同初始反馈；不导入旧T1/SCBO/Sobol的后续结果，也不以其最优点热启动。
先只跑扶圆柱瓶4、球到tray47、躺下圆柱到白区3，共3例，各额外16次。后两例是此前SCBO的退化实例，不能视为随机总体估计。
采用完全相同的正式反事实执行接口：纯运动学、同一运动生成器、IPOPT20次、每帧记录净空、继续完成净空违规轨迹；禁止物理步进。
重新生成并比对名义轨迹哈希，重放共同初始点和T1最终点核对反馈；T1最终点仅验证，不进入模型。
审计重放与初始点、额外搜索耗时分别记录；历史T1时间只作参考，不是同环境交错计时。
新增框架依赖导致 `uv.lock` 变化：从Git基线校验原锁的哈希，仅允许这一项显式迁移，其余冻结源码/后端/记录仍严格校验。

## 运行与恢复

```bash
uv sync --locked --extra bayes --extra research --extra ipopt
uv run --no-sync pytest -q tests/test_botorch_joint_search.py tests/test_botorch_joint_benchmark.py
uv run --no-sync python benchmark_botorch_joint.py
```

默认3进程，每进程数值库及Torch单线程。重复相同命令即恢复。
`--cases task/seed_00000 ... --extra 16 --output analysis_results/自定义目录` 可选择已有60例的子集。
初始点不计入额外预算。输出 `manifest.json`、逐例 `search.json/report.json`、原始评估、`summary.json/completion.json`；不关机。
依赖通过 `pyproject.toml` 的 `bayes` extra 和 `uv.lock` 固定；CPU Torch使用官方CPU索引，避免无关CUDA依赖。

## 官方参考

- [BoTorch](https://github.com/meta-pytorch/botorch)：模型、自动微分与采集函数优化。
- [BoTorch约束优化文档](https://botorch.org/docs/next/constraints)：独立目标与约束的可行性加权EI。
- [官方站点的GP分类约束示例](https://botorch.org/docs/v0.15.1/notebooks_community/clf_constrained_bo)：变分Bernoulli分类与约束BO（社区贡献示例）。
- [BoTorch论文](https://arxiv.org/abs/1910.06403)：框架来源；不能把本项目三输出组合表述成该论文专门验证过的机器人标注算法。

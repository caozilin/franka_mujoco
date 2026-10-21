# A/B 奇异性软保护设计

两种方案已接入共享单步 IPOPT、Block 目标及正式 counterfactual 后端。
当前仅完成公式、梯度和接口自检；未选取实验样本，未运行批量评测。
正式样本、权重、阈值等参数等待用户指定。现有默认目标不变，未自动启用新损失。

## 共同定义

输入 `s(q) = sigma_min(Dx^-1 Jg(q) Dq)`，完整 Panda 6×7 几何 Jacobian。
`Dx = diag(0.15,0.15,0.15,π/4,π/4,π/4)`；
`Dq = diag(2.175,2.175,2.175,2.175,2.61,2.61,2.61)`。
不删除释放轴，不截断 s 至 `[0,1]`。

令 `r=s/sw`，`sw>0` 为可配置的警戒阈值。公共目标为：

`J = wq ||q_t-q_(t-1)||² + lambda_EMA J_EMA + lambda_sigma phi(r)`。

`wq=1` 为此前协议；其他项只按明确配置启用。已有位置、姿态、关节范围和
容差约束沿用共享后端，阈值不加入不等式约束。两种方案都是软保护，允许
优化器用惩罚换取运动效率，不能保证 `s>=sw`。

## A：平方缺口

`phi_A = max(0,1-r)²`。

在 `0<=s<sw` 时，`dphi_A/ds = -2(1-r)/sw`；在 `s>=sw` 时为零。
阈值处函数值与一阶导数均为零。`s=0` 时值为 1，梯度大小为 `2/sw`。
运行模式：`delta_q_squared_sigma_min_squared_hinge`。

## B：倒数平方与数值正则化

未正则化形式为 `phi_B = max(0,1/r-1)²`，在 `0<s<sw` 时
`dphi_B/ds = -2(1-r)/(sw*r³)`，接近零时发散。

运行实现使用显式、可调的相对正则化参数 `epsilon>0`：

`phi_B_epsilon = [max(0,(1+epsilon)/(r+epsilon)-1)]²`

等价于 `[(1-r)/(r+epsilon)]²`（`r<1`），`r>=1` 时为零。
低于阈值时：

`dphi_B_epsilon/ds = -2(1-r)(1+epsilon)/(sw*(r+epsilon)³)`。

这使阈值仍精确位于 `sw`；不是把 s 截断为 `max(s,epsilon)`，因此不会
在极小 s 区域人为制造常数平台。`s=0` 时值为 `1/epsilon²`，导数为
`-2(1+epsilon)/(sw*epsilon³)`，均为有限值。`epsilon→0` 时趋于未正则化 B。
epsilon 是相对于阈值的无量纲尺度，对应 s 空间的分母偏移为 `epsilon*sw`。
运行模式：`delta_q_squared_sigma_min_reciprocal_squared_hinge`。

“Park 型”在此仅指用户指定的倒数平方形式；没有声称复现某篇文献的完整算法。

## 配置接口

| 参数 | 正式后端字段 | 含义 |
|---|---|---|
| A/B 模式 | `sqp_loss_profile` | 上述两个独立模式 |
| `wq, lambda_sigma, lambda_EMA` | `sqp_loss_weights` | 三元组，顺序固定 |
| `sw` | `sqp_sigma_min_warning_threshold` | 正的无量纲阈值 |
| `epsilon` | `sqp_sigma_min_reciprocal_epsilon` | B 的相对正则化参数 |

阈值配置默认值为 1，epsilon 配置默认值为 0.001，仅用于接口完整性，
不代表实验选值或经过验证的安全阈值。共享后端默认次目标权重仍为 0；
程序化工厂要求明确给出 `warning_threshold` 和 `sigma_min_weight`。

程序化入口为 `ObjectiveSettings.delta_q_squared_sigma_min_penalty`，参数
`kind` 选择 `squared_hinge` 或 `reciprocal_squared_hinge`。控制器支持通过
`set_loss_profile` 切换这两个模式，并可显式设置阈值及 epsilon。
UI 的现有默认选项保持不变，新模式先作为程序化/离线实验接口提供。
原有 `−s` 目标仍保留，默认未替换成 A 或 B。

所有参数随 `CounterfactualTrialSpec` 写入原始记录，目标分项统一记录为
`task_costs.sigma_min`。梯度通过解析 `dphi/ds` 与原有边界感知的 `ds/dq`
有限差分相乘；阈值以上精确返回零，不额外探测 SVD 梯度。
归一化指标采集口径不变，原始/归一化值继续分开保存。

后续对照应共享随机场景、冻结名义轨迹、初态和求解预算，保留求解失败；
样本及具体测评协议等待用户指定。除指标外，可记录阈值以下步数、
惩罚大小、迭代数与耗时，以区分保护收益和数值求解负担。

## 自检结果

116 项相关测试通过，`compileall` 与 `git diff --check` 通过。覆盖标量
公式、一般阈值与正则化下的解析导数、零点有限性、阈值处零损失/零梯度、
单步与 Block 的完整目标梯度、阈值以上不执行 SVD 差分、profile 切换与
参数保持、正式 FK 与物理分支参数路由（物理分支在执行前截停）、
现有归一化与基线目标回归。仅为实现自检，不构成 A/B 性能实验结果。

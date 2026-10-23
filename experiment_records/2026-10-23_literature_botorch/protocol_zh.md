# BoTorch代理模型的文献驱动对照

## 目的

上一轮普通Matérn/Gamma-MAP版本拟合和选点快，但在躺下圆柱3连续16次选择了净空不足5mm的点。
完整轨迹速度和净空均已进入训练，验收未误报成功。当前要检验代理模型设置能否改善搜索质量。

## 文献与模型

- DSP：采用Hvarfner等ICML2024提出的维数自适应长度尺度先验，调用BoTorch官方`get_covar_module_with_dim_scaled_prior(..., use_rbf_kernel=False)`。
  [论文](https://proceedings.mlr.press/v235/hvarfner24a.html)、[作者代码](https://github.com/hvarfner/vanilla_bo_in_highdim)。
- DSP+Warp：在DSP上，为速度和连续净空分别加入官方BoTorch Kumaraswamy输入变形，浓度先验按官方示例设置为LogNormal(0,sqrt(0.75))。
  输入变形依据[Snoek等，ICML2014](https://proceedings.mlr.press/v32/snoek14.html)，Kumaraswamy近似及MAP拟合遵循[官方教程](https://botorch.org/docs/next/tutorials/bo_with_warped_gp)。

Matérn5/2、独立常数均值、输出方差Gamma(2,0.15)、固定初始归一化和1e-6标准化回归噪声与上一轮保持一致。
这是在既有三模型CEI中对文献模型设置的对照，回归噪声选择适配项目的确定性闭环评估；不把原论文全部实验视为已复现。
求解模型仍为独立Bernoulli/probit变分GP，采用DSP核但不使用输入变形；其MLL直接作用于底层变分GP。
速度和净空的变形均由标准ExactGP训练路径学习，避免把仅作用于变分包装层的变形误认为已训练。

## 共同设置

共同初始点取此前缩减初始化，保留连续0–30°全域联合搜索。每例初始点之外16次；固定随机种子、1024候选、8次重启和100次拟合/选点迭代上限。
每例只导入共同初始化，旧T1、旧BoTorch等方法的后续结果都不进入新方法的训练。
使用扶圆柱瓶4、球到tray47、躺下圆柱3三个诊断实例；后续扩大验证时，应另列未参与选择模型的实例。
控制组为已保存的普通BoTorch结果及旧T1+16结果，关注最终合格最小速度、合格采样数量、逐预算曲线和分项耗时。

`benchmark_literature_botorch.py`在进程内临时注入搜索策略构造器，复用原实验worker及正式反事实评估器。
同一场景、名义轨迹哈希、IPOPT20次、逐帧净空、完整运动生成器、纯运动学、physics_steps=0、≥5mm验收逻辑保持不变。
重复初始化及旧T1最优点的闭环审计只作一致性验证，不进入模型。所有采样点及实际释放最大值均保存。

```bash
uv run --no-sync python benchmark_literature_botorch.py --profile dsp
uv run --no-sync python benchmark_literature_botorch.py --profile dsp_warp
```

输出分别位于`analysis_results/botorch_dsp_pilot_20261023/`和`analysis_results/botorch_dsp_warp_pilot_20261023/`。
相同命令可恢复；已完成时校验哈希并保留汇总。新实验使用新`--output`目录。
新旧方法的质量差异反映模型设置与自适应采样共同作用；必须依靠对应实验区分效果，不能仅从GP拟合收敛推断搜索更优。

## 预先固定的扩大验证

三例诊断实验后，DSP与DSP+Warp均在相同10例上额外16次验证，不根据某一方法的结果换seed。
选择规则为：已有60例中，每个任务排除上述三个诊断实例后，取数字seed最小者，共10个任务各1例。
因此，这些实例未用于本轮三个诊断样本上的模型设置选择；它们仍来自原有筛选队列，并非随机总体抽样。
完整名单由各自冻结manifest记录。

两种方法各160次新增搜索，所有旧T1后续点仅用作参照。实验采用5个worker；与5个worker的60例精确T1轨迹一致性检验并行，总计10个worker。
扩大验证重点在同预算的质量、失败类型和跨任务稳定性；此负载下耗时不作为与三例单独运行的严格配对计时。
输出：`analysis_results/botorch_dsp_holdout10_20261023/`、`analysis_results/botorch_dsp_warp_holdout10_20261023/`。

## 额外的困难实例验证

上述逐任务最小seed集合中，有较多实例的初始化已接近旧T1结果，不能单独据此判断搜索能力。
因此另固定10个困难实例：排除3例诊断和10例逐任务验证后，仅依据旧T1相对共同初始化的改善率筛选，要求改善>1%，按改善率降序选取，每任务最多2例，直到10例。
选择时不使用新方法的输出。两种profile仍使用同一名单、同一初始化和额外16次预算。

名单：球→tray109、圆柱→窄盒30、球→tray63、扶圆柱瓶27、扶长方体瓶45、扶长方体瓶6、稳定躺圆柱→tray13、圆柱→窄盒119、躺圆柱→tray32、扶圆柱瓶36。
旧T1相对初始化的改善为4.03%–11.99%，这些实例要求后续搜索作出实质改进。
输出：`analysis_results/botorch_dsp_hard10_20261023/`、`analysis_results/botorch_dsp_warp_hard10_20261023/`。
这组为按控制算法改善率定义的压力测试，统计时与逐任务集合分开报告，不能据其推断自然分布的总体失败率。

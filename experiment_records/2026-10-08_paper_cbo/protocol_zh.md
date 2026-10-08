# 论文约束贝叶斯优化：实验协议

## 方法与来源

采用 Gelbart、Snoek、Adams 的 **Bayesian Optimization with Unknown Constraints**（UAI 2014）：
有成功观测时采集函数为 EI × 可行概率；尚无成功观测时仅最大化可行概率。
来源：[论文](https://arxiv.org/abs/1403.5607)、[作者 Spearmint](https://github.com/HIPS/Spearmint)。

直接调用作者 GP、GPClassifier、slice sampling、elliptical slice sampling、EI 和超参数平均函数。
固定作者提交 `990d27d4477bbc9b0d5cfb2c950fc387decf6ea2`。
作者此版本默认使用 Beta 输入变换，保留该设置并同时引用
[Input Warping for Bayesian Optimization of Non-Stationary Functions，ICML 2014](https://proceedings.mlr.press/v32/snoek14.html)。
因此本实验名称为“作者 Spearmint 的约束 EI（含默认输入变换）”，不宣称逐字复刻 UAI 论文全部实验设置。

适配内容：在有限 5° 网格上枚举最大化采集函数；对确定性的仿真采用作者支持的 noiseless 回归、step 分类似然；
失败只提供二值标签、不提供速度；去掉固定维度并将各有效维度缩放到 [0,1]；
速度标准化只使用已观测的成功点；用本项目数据记录替代作者 MongoDB/作业调度器。
GP 核、先验、MCMC、输入变换和 EI 公式均沿用作者实现。
burn-in=100、MCMC 样本数=10、ESS thinning=10，后续拟合使用作者的链状态热启动。
搜索初始 4 点为固定随机种子的均匀无放回采样，对照组使用相同起始点。
所有初始点计入预算。网格全覆盖后停止，不重复计费。
均匀采样对照对应 Bergstra、Bengio 的
[Random Search for Hyper-Parameter Optimization（JMLR 2012）](https://jmlr.org/papers/v13/bergstra12a.html)，
本项目有限离散域使用无放回版本。

Python 2 原代码通过 fissix 转换为 Python 3；移除已经下线的 scipy.weave 导入，保留作者的 NumPy 回退；
分类器潜变量的缓存标识由进程随机化 hash 改为 SHA256。
NumPy 已移除的 `tostring()` 别名替换为等价的 `tobytes()`。
下载和转换脚本逐文件保存原始及转换后哈希。上游代码仅保存在忽略目录，不随本仓库再分发；遵循上游学术用途许可。
来源文件的哈希按 UTF-8 文本统一换行为 LF 后计算，转换后文件另外校验落盘字节哈希；Git 提交固定原始来源。
Spearmint 软件权利归属和许可声明见上游代码：Harvard、University of Toronto、Université de Sherbrooke / Socpra。

## 实验范围

- 主组：已有 4 个任务各 50 seed，共 200 个完整枚举实例。
- 补充组：当前 `custom_layouts/` 下全部 12 个自定义布局；逐个验证布局哈希与已有 5° 数据一致。
- 每个实例、每种方法运行 10 个固定搜索随机种子，预算上限 32 点，并报告 4/8/16/32 点的前缀结果。
- 用户已取消球→tray（35、96）与按按钮（3、19）的随机 seed 补充组；已生成数据保留但不纳入本实验。

复用完整枚举数据进行顺序回放：搜索器只拿到候选坐标和已查询结果，完整答案只交给独立评分过程。
不把逐维扫描、名义轨迹或者初始全 30° 运行的目标值作为免费观测。
初始全 30° 运行仅用于此前定义网格边界，其共同成本为每个实例另加 1 次仿真。
已有全枚举成本是验证基准，不作为在线算法的额外查询。

数据：

- `analysis_results/seed_pre_grid_prior_5deg_20261007/`
- `analysis_results/custom_layout_pre_grid_5deg_20261007/`
- 输出：`analysis_results/paper_cbo_20261008/`

统一沿用原实验：仅速度损失、实时系、Panda、H=1、5mm 标注净空限制、求解器拒绝即失败，POST 固定任务允许的 30°。
全零 PRE 不等于全零 PRE+POST。躺下圆柱自定义 01 的网格无成功点，但名义轨迹成功，单独列出。
这些网格最优值是给定 PRE 域及固定 POST 下的最优值，不是所有容差策略的全局最优。

## 可复现要求

- 搜索种子由主种子、任务/布局或 seed 标识、重复编号经 SHA256 导出，禁止 Python 内置 hash 派生种子。
- 初始化和 MCMC 使用独立随机流；作者的全局 NumPy RNG 在每次调用前后隔离。
- 候选按六维数值字典序排序；相同采集值取第一个候选；只用次数预算决定搜索终止。
- 每实例顺序更新；10 路并行只分配不同实例/重复，不使用完成先后顺序影响采样。
- 每次查询后持久化完整观测、超参数、链长度、潜变量和 RNG 状态，恢复时校验数据和配置哈希。
- 固定 uv.lock、作者提交、转换后源码哈希、解释器、依赖版本；每进程 BLAS/OMP 限制为 1 线程。
- 验收：相同条件重新运行逐点顺序一致；JSON 断点恢复与连续运行一致；串行与并行顺序一致。
- 跨硬件/数值库版本可能有浮点差异，环境改变视为条件改变并拒绝原地复用结果。

## 评价

主指标：在相同查询预算内找到成功且速度距本网格最优值不超过 1%/5% 的概率。
另报告找到任何成功点、命中最优速度、成功后的相对速度差、模型计算耗时。
未找到成功点不能以缺失速度参与平均值；也不能由有限预算未找到可行点就宣称不可达。
零可行网格只评估搜索行为与消耗，不计算速度最优性。

除全体统计外，单列网格大小大于查询预算的实例，避免小网格穷举后双方必然命中抬高结果。
置信区间在实例层成对 bootstrap（同实例全部搜索重复先平均），固定 bootstrap 随机种子。
主组是优先纳入历史失败/退化的困难样本，补充组是现有自定义布局；不外推为训练任务总体随机分布。

## 运行入口

```bash
uv sync --locked --extra research --extra ipopt
uv run --extra research python prepare_spearmint_reference.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
uv run --extra research python benchmark_paper_cbo.py \
  --data analysis_results/seed_pre_grid_prior_5deg_20261007 analysis_results/custom_layout_pre_grid_5deg_20261007 \
  --workers 10 --replicates 10 --budget 32
uv run --extra research python analyze_paper_cbo.py analysis_results/paper_cbo_20261008
```

完全重复实验使用新的 `--output` 目录；原目录重跑执行续算，并校验已保存配置。

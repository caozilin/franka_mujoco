# 竖直圆柱→白区seed 746：额外16续接至32次

按用户要求，将同一seed的T1速度搜索与T2直接J搜索从初始之外16次继续到32次，各新增16次反馈。来源为原60例配对实验的20观测检查点：4个共同初始、16个自适应点。保持固定POST、原连续域、模型/随机状态、冻结归一化与J参考速度不变，不能重启或换随机种子。复制原检查点到新目录，仅改变外层预算/输出位置和续搜身份；直接复用原`run_arm`及统一正式纯运动学后端，不新建执行循环。

PRE域仍是`[0,0,0,16.4394683198,0,29.9999999938]`。因此Ry−不能被搜索到正值，刚才单独30°拓展的J=0.9562630542447135点在该域外，只作事后对照，不加入GP观测。预算增加不等于扩大域。

J仍为`V/V_ref+0.03*R_SO3/30deg`，越低越好；完整可解和5mm净空是硬约束。T1最后按已观测最低J后处理，T2按J搜索和选择。报告额外16至32各步的最佳J、速度、PRE取值、实际方向峰值及净空，并核验原20观测和timing前缀不变。

原60例文件不覆盖，新输出`analysis_results/joint_t1_seed746_extra32_20261013`。两个arm顺序执行，复用精确坐标缓存，避免同seed并发写入同一oracle点。数值库单线程，不关机。

```bash
UV_CACHE_DIR=/tmp/franka_advice_uv_cache MUJOCO_GL=egl \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/snap/astral-uv/current/bin/uv run python continue_joint_t1_case.py
```

范围纠正：此前全30°轨迹虽然在POST失败，但seed 746的PRE 84帧已经完成，原Ry−=0是完整PRE统计。续搜采用的仍是此原PRE峰值域，本实验用来区分预算不足与域限制，而不把整条失败轨迹当作成功点。

结果文档按anti-defensive-writing技能整理，区分实际搜得收益和域外已知候选。

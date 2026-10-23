# 正式运行与预检区分

单实例预检已完成，输出为`analysis_results/dsp_random_60_extra32_20261023/`，
扶圆柱瓶4的32次配对预算及随机延长到同时间条件均通过，相关测试通过。
预检采用1worker，不将其计时混入正式10worker全60例结果。

正式60例全部重新执行，单独输出到：
`analysis_results/dsp_random_60_extra32_paired_20261023/`。

执行目录仍为冻结Groove后端工作区，命令：

```bash
UV_CACHE_DIR=/tmp/franka_joint_pre_post_uv_cache MUJOCO_GL=egl uv run --no-sync python -u -c "import runpy; runpy.run_path('/media/czl/sata/franka_my_code/franka_mujoco/benchmark_dsp_random_60.py', run_name='__main__')" --output /media/czl/sata/franka_my_code/franka_mujoco/analysis_results/dsp_random_60_extra32_paired_20261023 --workers 10
```

分析命令在主工作区执行，只读核验原始数据，生成analysis.json及comparison.csv：

```bash
uv run --no-sync python analyze_dsp_random_60.py --root analysis_results/dsp_random_60_extra32_paired_20261023
```

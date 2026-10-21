# 01、03固定POST的PRE二维3°完整枚举

来源：`analysis_results/custom_upright01_03_sequential_t1_extra16_20261020/`及对应原26点最终T1模型。仅测试竖直圆柱→白区自定义布局01、03，不重新搜索POST。

方向顺序：`[Rx−, Rx+, Ry−, Ry+, Rz−, Rz+]`。

| 布局 | 枚举轴 | 固定其他PRE上限 | 固定POST盒 |
|---|---|---|---|
| 01 | Ry−、Rz+ | Ry+=30°，Rz−=1.5358636792613922°；Rx±=0 | [0,0,0,0,30,30]° |
| 03 | Ry−、Rz− | Ry+=19.43941297087615°，Rz+=0°；Rx±=0 | [0,0,0,0,22.85892705302114,0]° |

固定值采用各自原PRE速度最优搜索盒，而非实际释放峰值标注。这与此前最终GP曲面是同一个条件切片。

两轴均严格取0,3,…,30°，每例121点，总计242点；不为对齐原BO最优点插入额外坐标。离网格的原BO结果单独保留，不能把3°网格最优当成连续真值或四维全局真值。

## 执行与冻结

调度脚本`benchmark_custom_pre_truth_grid.py`复用既有`benchmark_selected_pre_surface.initialize_worker/evaluate_point`，每个worker复用正式`PreparedNominalTrial`，轨迹仍由同一个公开counterfactual后端评估；没有新控制或物理执行循环。10个进程、每进程单数值线程、纯运动学、IPOPT20次、EMA权重1，保留原布局、名义轨迹及元数据。每个worker重新构造名义轨迹后必须与原名义SHA256一致。

完整运动学可解且桌面净空≥5mm才合格。中断轨迹的速度、净空不作为完整实测值。完整但仅净空失败的速度允许保留。

原GP完全冻结：直接从已审计的最终26点模型曲面取相同3°坐标的预测，不接入任何枚举反馈，不重新拟合。取值均为原预测显示网格中的精确坐标。输入模型JSON、原检查点、所有实测原始反馈均核验SHA256。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl \
uv run python -u benchmark_custom_pre_truth_grid.py --workers 10
uv run python render_custom_pre_truth_comparison.py
```

同一执行命令可复用已保存的精确盒缓存；配置或后端变更时不混用结果。

## 输出

`analysis_results/custom_upright01_03_pre_truth_3deg_20261020/manifest.json`冻结切片及模型；顶层`summary.json`的`complete`为最终完成依据。
逐例位于`cases/geometry_region_cylinder_upright/layout_01`与`layout_03`，包括121点`summary.json`、原始`evaluations/*/trial.json`、`truth-comparison.html`及可视化溯源。

速度图使用同一z范围和联动视角。左侧仅GP曲面及原BO真实观测投影，不把预测网格画成实测点；右侧完整实测点按网格分片线性连接，单元有失败顶点即不连面。成败图右侧只显示离散0/1，不平滑成成功概率；净空图不跨失败空洞连接。页面同时包含求解、净空的预测与实测对比。

绘图库D3 v7.9.0固定版本及许可证随图内嵌，避免打开图时的外部网络等待；旧公共3D控制器与渲染器文件保持不变。

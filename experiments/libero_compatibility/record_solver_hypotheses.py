from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
r=ROOT/'results'
a=np.load(r/'baseline_libero_10_00/observations.npz')
rows=[]
for name,label in [('final_libero_10_00','新版默认'),('drift_no_native','仅关闭 Native CCD'),('drift_no_multiccd','仅关闭 MultiCCD'),('drift_legacy_collision','关闭两项 CCD'),('drift_no_islands','仅关闭约束岛分组'),('drift_old_warmstart','仅恢复 forward 的旧 warmstart 更新'),('drift_legacy_combined','CCD + 约束岛 + warmstart 组合恢复')]:
 d=json.loads((r/name/'report.json').read_text());b=np.load(r/name/'observations.npz')
 err=np.linalg.norm(a['eef_position']-b['eef_position'],axis=1)
 rows.append(dict(case=name,label=label,success=d['task_success'],max_error_mm=float(err.max()*1000)))
 if name.startswith('drift_'):
  assert not json.loads((r/name/'diagnostic.json').read_text())['tasktol_optimizer_imported']
result=dict(date='2026-10-20',profiles=rows,
 sources=['https://mujoco.readthedocs.io/en/3.3.7/changelog.html#version-3-3-6-september-15-2025','https://mujoco.readthedocs.io/en/3.3.5/computation/#convex-collisions'],
 conclusion='Solver history/islanding and collision settings affect the replay, but single-factor restoration did not fix it; combination reduced max error to about 21 mm without task success. Exact root implementation change remains unconfirmed.')
(ROOT/'solver_hypotheses.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
table='\n'.join('| '+x['label']+' | '+('成功' if x['success'] else '失败')+' | '+format(x['max_error_mm'],'.6f')+' |' for x in rows)
text=f"""# 可能原因与追加验证 · 2026-10-20

TaskTol/IPOPT 未参与。以下将官方明确的版本变化、实际对照结果和待验证机制分开记录。

## 1. 接触点生成与摩擦约束（有直接测量支持）

相同状态和控制下，默认新旧引擎在手指/橙汁盒上的接触点相差约数微米，计算的接触约束力矩不同。接触点、法向/切向基、约束 Jacobian 与摩擦锥都会影响接触力矩；目前只直接确认接触点及约束力差异，其余需逐项对照。

关闭 Native CCD/MultiCCD 后仍未恢复旧轨迹，因此 CCD 开关不足以解释全部差异。

## 2. forward 与 warmstart 的调用语义（官方确认，单因素未修复）

MuJoCo 3.3.6 将 qacc_warmstart 更新从接触求解结束移到 mj_step 结束。旧版反复 mj_forward 会沿用刚求出的初值继续收敛，新版 forward 不再产生此副作用。robosuite 环境步进和控制器更新都调用 sim.forward，因此相同调用代码可能对应不同的接触求解历史。

按官方迁移说明在每次 sim.forward 后执行 qacc_warmstart ← qacc，单独恢复后依然失败，最大误差几乎不变。故这是兼容性因素，尚不能认定为主因。

## 3. 约束岛分组与数值求解实现（官方确认，剩余重点）

3.3.6 将约束岛分组改为默认开启。分组/整体求解、求解初值、摩擦约束的激活状态和收敛细节都可能改变有限迭代下的结果。单独关闭分组未修复；组合恢复旧行为后误差明显减小，但仍失败。

当前相同状态、相同 ctrl 的原生物理对照已排除策略/优化器先产生不同动作。进一步应比较接触 Jacobian、摩擦基、约束正则化、残差与迭代终止条件，并进行 MuJoCo 版本二分。

## 4. 模型编译与惯性表示（优先级较低）

资产文件、已比较的质量、主惯性值、摩擦、阻尼、solref/solimp 和执行器参数一致。部分 mesh 的局部表示不同，恢复父坐标系后顶点云近乎一致。没有证据支持厘米级的物体形状或坐标错误；完整惯性张量和凸包内部表示仍可进一步核对。

## 追加实验结果

| 设置 | 长任务成功 | 相对原环境最大末端差 mm |
|---|---|---:|
{table}

组合恢复仅将最大误差从约 60 mm 降到约 21 mm，未恢复任务成功。这证明这些兼容行为影响回放，不能据此将某个单项认定为唯一根因。

6 cm 是整个 285 步回放的最大轨迹差，起初不是这个量级。接触分叉后抓取关系改变，随后仍执行相同示范动作而没有物体级纠错，导致差异扩大。

[官方 3.3.6 变更记录](https://mujoco.readthedocs.io/en/3.3.7/changelog.html#version-3-3-6-september-15-2025) · [碰撞算法说明](https://mujoco.readthedocs.io/en/3.3.5/computation/#convex-collisions) · [实验数值](solver_hypotheses.json) · [首次分叉诊断](DRIFT_DIAGNOSIS.md)
"""
(ROOT/'HYPOTHESES.md').write_text(text)
print(json.dumps(result,ensure_ascii=False))

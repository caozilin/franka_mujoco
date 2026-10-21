# LIBERO × TaskTol 单进程兼容性验证 · 2026-10-20

结论：**增加一个局部 API 适配后，MuJoCo 3.10 / Python 3.12 / NumPy 2.5 环境可以运行原生 LIBERO，并调用原 TaskTol 的运动学代码。物理回放尚不等价。**

| 任务集（各 task 0） | 动作数 | 原 MuJoCo 3.2.3 | 新 MuJoCo 3.10 | 末端最大差异 mm |
|---|---:|---|---|---:|
| libero_spatial | 93 | 成功 | 成功 | 0.799 |
| libero_object | 153 | 成功 | 成功 | 0.325 |
| libero_goal | 137 | 成功 | 成功 | 0.249 |
| libero_10 | 285 | 成功 | 失败 | 60.006 |

每一对使用相同 BDDL、初始状态、动作、种子、10 次 settling 和 20 Hz。原环境 4/4 成功，新环境 3/4 成功；这是各任务集一条示范的诊断结果，不是整个任务集的成功率估计。

长任务从处理帧 52 开始出现大于 1 mm 的末端轨迹差异，最大约 60 mm。主视角结果可见旧环境将目标物放入篮中，新环境未完成目标。新旧 robosuite 的 833 个资产文件内容完全一致，LIBERO 资产始终读取原地址。

4 条新环境回放的 TaskTol FK/Jacobian 对齐均通过；8 段视频均完整解码，格式为 H.264、256×256、20 Hz。79 项材料与接口检查，失败项：无。质量矩阵桥接的 4 项单元测试通过；依赖一致性检查通过。

API 适配只将 robosuite 1.4.1 的 `mj_fullM(model, dst, qM)` 调用转为 MuJoCo 3.10 的 `mj_fullM(model, data, dst)`，继续执行原控制器函数。未修改安装包、LIBERO 源码或 TaskTol 算法。FK 诊断在独立状态副本中 forward，避免把 mj_step 后滞后的派生字段与新 qpos 混用。

本次使用原 OSC 控制器，**没有启用 TaskTol 容差优化或关节目标跟踪**。下一步应先定位新版长任务的回放漂移，或验证保留 LIBERO 原物理版本的共享核心方案；目前不建议把新环境直接替代正式 LIBERO 评测环境。

详见 [逐项数据](summary.json)、[视频与图片](report.html)、[复现说明](README.md)。各次失败及修复记录保留在 `results/attempt_*` 与 `results/unmodified`。

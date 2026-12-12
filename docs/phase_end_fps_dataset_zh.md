# 阶段末 FPS 容差数据集

`regenerate_phase_end_fps_dataset.py` 读取旧数据集的 800 条标注示范，
通过共用 counterfactual 后端重新执行选定的 CBO 数值边界，保存每个子任务
APP、EXEC 最后一个有效控制步的有符号三维偏移。按子任务和阶段顺序拼接，
保留 `‖z‖∞ >= 2°` 的候选，以零向量为不占名额的虚拟锚点做欧氏 FPS。
每任务取前 10 条；距离相同时优先 seed 较小的样本。

```bash
MUJOCO_GL=egl UV_CACHE_DIR=/tmp/franka-uv-cache uv run python regenerate_phase_end_fps_dataset.py vectors --workers 8
MUJOCO_GL=egl UV_CACHE_DIR=/tmp/franka-uv-cache uv run python regenerate_phase_end_fps_dataset.py select
MUJOCO_GL=egl UV_CACHE_DIR=/tmp/franka-uv-cache uv run python regenerate_phase_end_fps_dataset.py dataset --workers 8 --render-workers 4
```

新数据保存在 `datasets/panda_16x50_mix20_phase_end_fps_20261211`，
名义来源保存在 `datasets/panda_16x50_nominal_20261211/nominal`。
该目录由删除旧容差数据后的原混合目录改名而来；目录中仅含 800 条名义数据。
名义轨迹和视频逐文件校验复制；物理 probe 和渲染复用现有采集执行链。
用户要求删除旧容差观测数据时，先将原始来源 manifest 冻结在工作目录的
`source_dataset_manifest.json`，后续 provenance 使用该快照的摘要；旧目录
中的 `tolerance` 可单独删除。新数据和原始 CBO trial 不依赖旧容差视频。
发布时也将来源快照保存到新数据集根目录，并在 manifest 中记录文件名与摘要。
来源目录改名时更新脚本与当前 manifest 的来源路径，并保存
`source_dataset_rename.json` 记录旧址和新址。参与摘要校验的历史回放记录及
标签中的录制时路径保留原值，实际读取来源由脚本当前路径确定。

部分原始标签使用旧 `fixed_axis_xyz_rpy` 坐标约定。新目录中的这些标签
沿用原始数值边界，并要求同一轨迹、标签和选定 trial 的当前坐标回放成功、完整，
且向量、边界、来源 SHA256 均匹配后，才通过正式标签写入接口发布当前约定。
`source.chart_revalidation` 保存原标签及回放记录的路径与摘要。
原始配对标签若缺少 observed-to-semantic 映射，仅在已验证的单语义子任务条件下，
将记录中的各 observed 索引映射到语义子任务 0，包括严格的终末返回阶段。
这是数值边界在当前 APP ZXY / EXEC XYZ 坐标下的重新验证；没有重新执行 CBO 搜索，
也没有声称旧 XYZ 边界盒与新 APP ZXY 边界盒表示相同的旋转集合。
已有当前约定的名义标签保持原文件摘要，修改后的目标标签会使续跑失败。

FPS 的原点锚点表示零偏移区域已被覆盖，因此不会保证低幅度样本的配额。
`seed_selection.json` 记录候选与初选顺序，`physical_selection.json` 记录
按该顺序通过物理验证的最终 seed；物理失败时沿 FPS 队列继续寻找。

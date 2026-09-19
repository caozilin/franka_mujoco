# 创造模式与自定义布局

主 UI 的 **CREATION MODE** 用于直接编辑当前场景的初始布局。进入模式时，
当前 seed 已生成的布局会成为编辑起点，同时 seed 输入框被锁定。

## 操作

- 在主相机窗口单击物体、容器或目标区域进行选择；
- 主相机中的半透明青绿色点阵表示 seed 初始化器允许的基础 XY 候选区域；
- 按住鼠标左键拖动，修改世界坐标系中的 X/Y；
- 滚动鼠标滚轮，每格修改 5 度 yaw；
- 也可以在主控制窗口输入精确的 X、Y 和 yaw 后点击 `APPLY`；
- `RESET` 恢复本次进入创造模式时的布局；
- `EXPORT` 输入布局名并确认后，保存版本化 JSON 布局；
- `IMPORT` 从当前场景的布局名称列表中选择并加载；布局可跨机器人复用。

完成编辑后，该布局会成为当前场景的新重置基准。即使已经退出创造模式或执行过
预设任务，`RESET SCENE + HOME` 仍会恢复自定义布局，而不是重新应用 seed。
只有修改 seed/域随机化设置、导入另一布局或切换场景才会替换这个基准。

机器人、桌子和相机不可编辑。创造模式不执行碰撞、桌面边界或可达性约束。
候选区域是桌面内缩范围与机器人平面可达环的交集；具体物体的几何尺寸、旋转后
footprint 和多物体间距会进一步缩小实际可采样中心范围。该点阵仅供参考，不限制
用户拖拽。
动态物体在编辑期间会保持在指定位置；退出创造模式后恢复正常物理。点击
`EXECUTE` 会自动退出创造模式，然后沿用正式的预设规划、控制、物理步进和
评估链路。

## 后端复现

布局固定保存在项目目录：

```text
custom_layouts/<scene>/<layout_name>.json
```

JSON 中的 `robot` 只记录创建来源，不参与导入校验。布局名允许字母、数字、点、
下划线和连字符，最多 64 个字符。导出的文件可以
直接传给 main worker：

```bash
uv run python main.py \
  --scene "Blocks" \
  --robot panda \
  --custom-layout /absolute/path/to/layout.json
```

离线代码使用与 UI 相同的接口：

```python
from tasktol.simulation.layouts import apply_custom_layout, load_custom_layout

layout = load_custom_layout("layout.json")
apply_custom_layout(scene_manager, data, layout, robot="panda")
```

导入时会校验格式版本、场景、variant 以及完整的活动实体集合。布局记录
每个实体的完整 XYZ 和四元数，从而精确复现；UI 只修改其中的 X/Y/yaw。

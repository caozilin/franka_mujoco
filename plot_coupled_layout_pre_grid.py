"""Plot completed PRE slices; surfaces contain successful measured cells only.

Usage: uv run python plot_coupled_layout_pre_grid.py <summary.json> [...]
Uses matplotlib when available; the project simulations do not depend on it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def plot(path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    source = json.loads(path.read_text())
    expected = int(np.prod(source["grid_shape"]))
    if source["point_count"] != expected:
        raise ValueError(f"Incomplete grid: {source['point_count']}/{expected}")
    points = source["points"]
    valid = [p for p in points if p["success"] and p["velocity_change_rad_s"] is not None]
    # Matplotlib exposes the first (JP) family of the system Noto CJK TTC;
    # it includes the Chinese glyphs even when fontconfig calls it SC.
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 11})
    fig = plt.figure(figsize=(11, 8.8))
    ax = fig.add_subplot(111, projection="3d")
    by_index = {tuple(p["grid_index"]): p for p in points}
    values = [p["velocity_change_rad_s"] for p in valid]
    norm = TwoSlopeNorm(vmin=min([-1e-6] + values), vcenter=0,
                        vmax=max([1e-6] + values))
    cmap = plt.get_cmap("coolwarm")
    vertices, colors = [], []
    for ix in range(source["grid_shape"][0]-1):
        for iy in range(source["grid_shape"][1]-1):
            corners = [by_index[(ix, iy)], by_index[(ix+1, iy)],
                       by_index[(ix+1, iy+1)], by_index[(ix, iy+1)]]
            if not all(p["success"] and p["velocity_change_rad_s"] is not None for p in corners):
                continue
            vertices.append([(p["reduction_x_deg"], p["reduction_y_deg"],
                              p["velocity_change_rad_s"]) for p in corners])
            colors.append(cmap(norm(np.mean([p["velocity_change_rad_s"] for p in corners]))))
    if vertices:
        ax.add_collection3d(Poly3DCollection(vertices, facecolors=colors,
                                           edgecolors=(0.25, 0.25, 0.25, 0.18), linewidths=0.4, alpha=0.75))
    if valid:
        ax.scatter([p["reduction_x_deg"] for p in valid],
                   [p["reduction_y_deg"] for p in valid],
                   [p["velocity_change_rad_s"] for p in valid],
                   c=values, cmap=cmap, norm=norm, s=12, depthshade=False)
    xmax = max(p["reduction_x_deg"] for p in points)
    ymax = max(p["reduction_y_deg"] for p in points)
    ax.add_collection3d(Poly3DCollection([[(0, 0, 0), (xmax, 0, 0),
                                         (xmax, ymax, 0), (0, ymax, 0)]],
                                        facecolors="#59a7e8", edgecolors="#2479b6", alpha=0.13))
    best = min(valid, key=lambda p: p["velocity_change_rad_s"]) if valid else None
    if best:
        x, y, z = (best[k] for k in ("reduction_x_deg", "reduction_y_deg", "velocity_change_rad_s"))
        ax.scatter([x], [y], [z], c="#d7263d", s=85, marker="D", edgecolors="white", depthshade=False)
        ax.text(x, y, z, f'  最优 Δv={z:.4f}', fontsize=10, color="#aa1630")
    ax.set_xlabel(f'{source["directions"][0]} 上限削减量 (°)', labelpad=12)
    ax.set_ylabel(f'{source["directions"][1]} 上限削减量 (°)', labelpad=12)
    ax.set_zlabel("平均关节速度变化 (rad/s)", labelpad=12)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    plotted_z = [0.0] + values
    zmin, zmax = min(plotted_z), max(plotted_z)
    padding = max((zmax-zmin)*0.10, 0.001)
    ax.set_zlim(zmin-padding, zmax+padding)
    ax.view_init(elev=27, azim=-135)
    ax.set_box_aspect((1, 1, 0.72))
    title = "竖直圆柱 → 白色区域｜03" if "upright" in source["task_id"] else "躺下圆柱 → 白色区域｜01"
    fig.suptitle(title + "｜PRE 双方向容差切片", fontsize=17, y=0.965)
    fig.text(0.5, 0.915, f'2° 网格 · 成功 {len(valid)}/{len(points)} · 名义速度 {source["nominal_velocity_rad_s"]:.5f} rad/s', ha="center")
    caption = "Δv = 当前速度 − 名义速度；负值表示改善。仅展示成功点，失败组合留空。"
    if not valid:
        caption = "本切片没有成功点：仅绘制名义参考，不生成指标点、成功曲面或最优点。"
    fig.text(0.5, 0.875, caption, ha="center", fontsize=10)
    other = [(d, round(v, 3)) for i, (d, v) in enumerate(zip(("Rx−", "Rx+", "Ry−", "Ry+", "Rz−", "Rz+"), source["initial_pre_bounds_deg"]))
             if i not in source["direction_indices"] and v > 1e-6]
    fixed = "，".join(f"{d}={v}°" for d, v in other) or "其余 PRE 方向均为 0°"
    post = ", ".join(f"{v:g}" for v in source["post_bounds_deg"])
    fig.text(0.5, 0.035, f"固定：{fixed}；POST=[{post}]°（Rx−, Rx+, Ry−, Ry+, Rz−, Rz+）", ha="center", fontsize=9)
    handles = [Line2D([], [], color="#2479b6", label="名义轨迹：Δv=0")]
    if valid:
        handles.insert(0, Line2D([], [], marker="o", linestyle="", color="#2b83ba", label="成功采样 / 曲面"))
        handles.append(Line2D([], [], marker="D", linestyle="", color="#d7263d", label="成功点中最优"))
    ax.legend(handles=handles,
              loc="upper left", bbox_to_anchor=(0.0, 0.98), frameon=False, fontsize=10)
    fig.subplots_adjust(left=0.01, right=0.86, bottom=0.075, top=0.855)
    if valid:
        color_ax = fig.add_axes((0.89, 0.23, 0.018, 0.42))
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=color_ax, label="成功点 Δv (rad/s)")
    output = path.with_name("pre_grid_3d.png")
    fig.savefig(output, dpi=200, facecolor="white")
    fig.savefig(path.with_name("pre_grid_3d.pdf"), facecolor="white")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.summaries:
        print(plot(path))


if __name__ == "__main__":
    main()

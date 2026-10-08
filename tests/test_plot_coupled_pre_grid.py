import json

import pytest

pytest.importorskip("matplotlib")

from plot_coupled_layout_pre_grid import plot


def test_plot_records_success_surface_and_nominal_reference(tmp_path, monkeypatch):
    from mpl_toolkits.mplot3d.axes3d import Axes3D
    plotted_z, limits = [], []
    original_scatter, original_set_zlim = Axes3D.scatter, Axes3D.set_zlim

    def scatter(self, xs, ys, zs=0, *args, **kwargs):
        plotted_z.extend(zs)
        return original_scatter(self, xs, ys, zs, *args, **kwargs)

    def set_zlim(self, *args, **kwargs):
        result = original_set_zlim(self, *args, **kwargs)
        limits.append(result)
        return result

    monkeypatch.setattr(Axes3D, "scatter", scatter)
    monkeypatch.setattr(Axes3D, "set_zlim", set_zlim)
    points = [
        {"grid_index": [ix, iy], "reduction_x_deg": float(ix*2),
         "reduction_y_deg": float(iy*2), "velocity_change_rad_s": (ix+iy)*0.1-0.2,
         "success": not (ix == 1 and iy == 1)}
        for ix in range(2) for iy in range(2)
    ]
    points[-1]["velocity_change_rad_s"] = 999
    payload = {"grid_shape": [2, 2], "point_count": 4, "points": points,
               "task_id": "geometry_region_cylinder_upright", "directions": ["Rz-", "Ry-"],
               "direction_indices": [4, 2], "initial_pre_bounds_deg": [0, 0, 2, 0, 2, 0],
               "post_bounds_deg": [0, 0, 0, 0, 30, 30],
               "nominal_velocity_rad_s": 0.5, "best_successful_point": points[0]}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(payload))
    png = plot(path)
    assert png.stat().st_size > 1000
    assert png.with_suffix(".pdf").stat().st_size > 1000
    assert 999 not in plotted_z
    assert limits[-1][1] < 1  # Failed diagnostic values cannot stretch the axis.
    payload["point_count"] = 3
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Incomplete"):
        plot(path)

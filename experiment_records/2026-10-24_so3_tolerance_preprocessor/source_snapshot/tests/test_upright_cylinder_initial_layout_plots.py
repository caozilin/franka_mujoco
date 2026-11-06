"""Plot statistics and failure labels must not imply a failed speed exists."""
from pathlib import Path

import numpy as np
import pytest

from figures.gen_fig_upright_cylinder_initial_layouts import describe, render_fallback


def row(seed, category, source=(-20, 0), target=(15, 5)):
    source, target = np.array(source), np.array(target)
    center=np.array((.49,0))
    polygon=np.array(target)/100+center+np.array(((-.03,-.03),(.03,-.03),(.03,.03),(-.03,.03)))
    return dict(seed=seed,category=category,selected=category!="full30_velocity_better_or_equal",
        source_table_xy_cm=source.tolist(),target_table_xy_cm=target.tolist(),
        displacement_xy_cm=(target-source).tolist(),
        source_body="paper_object_cylinder_medium_upright",source_radius_m=.015,
        table_center_world_xy_m=center.tolist(),target_polygon_world_m=polygon.tolist(),
        relative_velocity_change=None if category=="full30_failed" else .05)


def test_statistics_keep_failed_observations_out_of_velocity_worse_group():
    stats=describe([row(17,"full30_velocity_worse"),row(83,"full30_failed"),
                    row(0,"full30_velocity_better_or_equal",source=(0,0),target=(5,5))])
    assert stats["selected_25"]["n"]==2
    assert stats["velocity_worse_24"]["n"]==1
    assert stats["velocity_worse_24"]["mean_abs_transfer_x_cm"]==35
    assert stats["velocity_worse_24"]["abs_transfer_x_at_least_20cm"]==1
    assert stats["other_836"]["abs_transfer_x_at_least_20cm"]==0


@pytest.mark.skipif(not Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').exists(),
                    reason="CJK font required for raster rendering")
def test_svg_and_png_use_actual_failed_seed_and_true_geometry(tmp_path):
    from PIL import Image
    rows=[row(seed,"full30_velocity_worse") for seed in range(24)]
    rows += [row(83,"full30_failed"),row(100,"full30_velocity_better_or_equal")]
    render_fallback(dict(rows=rows),tmp_path)
    overview=(tmp_path/'upright_cylinder_position_overview.svg').read_text()
    assert '求解失败（seed 83）' in overview
    assert '求解失败（seed 697）' not in overview
    selected=(tmp_path/'upright_cylinder_selected_25.svg').read_text()
    assert 'seed 83 | 求解失败' in selected
    assert 'seed 83 | 速度' not in selected
    overlay=(tmp_path/'upright_cylinder_overlay_25.svg').read_text()
    assert '25 组初始布局叠加' in overlay
    assert '求解失败 seed 83' in overlay
    assert overlay.count('<circle ')==25
    with Image.open(tmp_path/'upright_cylinder_selected_25.png') as image:
        assert image.size==(2000,2440)

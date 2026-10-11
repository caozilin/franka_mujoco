"""Reconstruct audited initial layouts without planning or running trajectories.

Extraction uses the project's uv environment and existing scene initializer.
Rendering may use the bundled plotting runtime if matplotlib is not installed
in the project. Both stages consume/save the same immutable experiment data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DEFAULT = REPO / "analysis_results/difficult_seed_screen_domain_randomized_kinematic_20261010_table_bounded_v59"
TASK = "geometry_region_cylinder_upright"


def read(path):
    return json.loads(path.read_text())


def extract(experiment):
    import mujoco
    from benchmark_seed_pre_grid_prior import code_fingerprint
    from tasktol.simulation.loader import load_scene_model
    from tasktol.simulation.randomization.objects import ObjectLayoutLimits, ObjectLayoutRandomizer
    from tasktol.simulation.randomization.table import TableRandomizer
    from tasktol.simulation.scenes import SceneManager

    manifest = read(experiment / "manifest.json")
    if code_fingerprint() != manifest["backend_code_sha256"]:
        raise ValueError("Backend code changed; cannot assert identical initial layouts")
    task = next(t for t in read(experiment / "summary.json")["tasks"] if t["task_id"] == TASK)
    model = data = manager = randomizer = table_randomizer = None
    rows = []
    for seed in range(task["tested_seeds"]):
        pair = read(experiment / TASK / f"seed_{seed:05d}" / "pair.json")
        raw_path = Path(pair["raw_trial_paths"][0])
        assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == pair["raw_trial_sha256"][0]
        result = read(raw_path)["rollout"]["counterfactual_result"]
        spec, env = result["spec"], result["domain_randomization"]
        assert spec["custom_layout_path"] is None and not spec["workspace_boundary"]
        if model is None:
            model = load_scene_model(spec["scene"], spec["robot_uid"])
            data = mujoco.MjData(model)
            manager = SceneManager(model, loaded_scene=spec["scene"])
            manager.activate(data, spec["scene"])
            table_id = model.body("work_surface").id
            table_randomizer = TableRandomizer(model.body_pos[table_id].copy())
            randomizer = ObjectLayoutRandomizer(model, manager,
                limits=ObjectLayoutLimits(minimum_clearance_m=spec["object_clearance_m"]))
        pose = table_randomizer.sample(spec["environment_seed"])
        model.body_pos[table_id] = pose.position
        manager.set_workspace_offset(data, pose.offset)
        layout = randomizer.apply(data, spec["seed"], variant_index=spec["scene_variant_index"])
        np.testing.assert_allclose(pose.offset, env["table_offset_m"], atol=1e-12)
        np.testing.assert_allclose(layout.table_bounds_xy, env["table_bounds_xy_m"], atol=1e-12)
        assert set(manager.active_body_names) == set(env["active_scene_bodies"])
        objects = manager.layout_objects(data)
        source = next(o for o in objects if o.body_name.startswith("paper_object_"))
        target = next(o for o in objects if o.body_name.startswith("paper_decal_"))
        target_polygon = next(p.footprint for p in layout.placements if target.body_name in p.names)
        recorded = env["white_region_footprints_xy_m"][0]
        assert recorded["body_name"] == target.body_name
        np.testing.assert_allclose(target_polygon, recorded["footprint"], atol=1e-12)
        center = layout.table_bounds_xy.mean(axis=1)
        speed_delta = pair["relative_velocity_change"] if pair["comparable"] else None
        rows.append(dict(seed=seed, selected=pair["selected"], category=pair["category"],
            source_body=source.body_name, source_world_m=source.position.tolist(),
            target_world_m=target.position.tolist(), target_quaternion=target.quaternion.tolist(),
            target_polygon_world_m=target_polygon.tolist(),
            source_radius_m=float(model.geom_size[int(source.geom_ids[0]), 0]),
            table_center_world_xy_m=center.tolist(), table_bounds_world_xy_m=layout.table_bounds_xy.tolist(),
            source_table_xy_cm=((source.position[:2]-center)*100).tolist(),
            target_table_xy_cm=((target.position[:2]-center)*100).tolist(),
            displacement_xy_cm=((target.position[:2]-source.position[:2])*100).tolist(),
            relative_velocity_change=speed_delta,
            full30_velocity_rad_s=pair["full30"]["velocity_rad_s"],
            nominal_velocity_rad_s=pair["nominal"]["velocity_rad_s"],
            full30_reason=pair["full30"]["reason"]))
    selected = [r for r in rows if r["selected"]]
    assert len(selected) == 25
    return dict(task=TASK, experiment=str(experiment.resolve()),
        backend_sha256=manifest["backend_code_sha256"],
        reconstruction="existing SceneManager/TableRandomizer/ObjectLayoutRandomizer; no planner or rollout",
        validation="raw hashes, identical backend, variant bodies, table offset/bounds, exact white footprint",
        coordinate_system="World XYZ saved; plots subtract per-seed table XY center, in cm",
        rows=rows, selected_seeds=[r["seed"] for r in selected],
        selected_categories=dict(Counter(r["category"] for r in selected)))


def describe(rows):
    result = {}
    for name, group in [("selected_25", [r for r in rows if r["selected"]]),
                        ("velocity_worse_24", [r for r in rows if r["category"] == "full30_velocity_worse"]),
                        ("other_836", [r for r in rows if not r["selected"]])]:
        source = np.array([r["source_table_xy_cm"] for r in group])
        target = np.array([r["target_table_xy_cm"] for r in group])
        delta = target-source
        result[name] = dict(n=len(group), source_mean_xy_cm=source.mean(axis=0).tolist(),
            target_mean_xy_cm=target.mean(axis=0).tolist(),
            source_positive_y=int((source[:, 1]>0).sum()), target_positive_y=int((target[:, 1]>0).sum()),
            target_y_above_source=int((delta[:, 1]>0).sum()),
            target_x_beyond_source=int((delta[:, 0]>0).sum()),
            mean_abs_transfer_x_cm=float(np.abs(delta[:, 0]).mean()),
            abs_transfer_x_at_least_20cm=int((np.abs(delta[:, 0])>=20).sum()),
            abs_target_x_at_least_15cm=int((np.abs(target[:, 0])>=15).sum()),
            same_y_side=int((source[:, 1]*target[:, 1]>0).sum()),
            mean_transfer_distance_cm=float(np.linalg.norm(delta, axis=1).mean()),
            source_sizes=dict(Counter(r["source_body"].split("_")[-2] for r in group)))
    return result


def render(payload, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Circle, Polygon, Rectangle
    from matplotlib.lines import Line2D

    chinese = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    font = FontProperties(fname=chinese) if chinese.exists() else FontProperties(family="DejaVu Sans")
    plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False,
        "font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": 300})
    blue, orange, red = "#0072B2", "#E69F00", "#D55E00"
    rows = payload["rows"]
    chosen = [r for r in rows if r["selected"]]
    legend = [Line2D([], [], marker="o", color=blue, linestyle="none", label="圆柱初始位置"),
        Line2D([], [], marker="s", markerfacecolor="white", color="#333333", linestyle="none", label="白色目标区（真实尺寸/朝向）"),
        Line2D([], [], color="#888888", label="圆柱 → 白区"),
        Line2D([], [], color=red, label="红色标题：求解失败，无退化速度")]
    fig, axes = plt.subplots(5, 5, figsize=(12, 14), sharex=True, sharey=True)
    for ax, row in zip(axes.flat, chosen):
        center = np.array(row["table_center_world_xy_m"])
        source, target = np.array(row["source_table_xy_cm"]), np.array(row["target_table_xy_cm"])
        polygon = (np.array(row["target_polygon_world_m"])-center)*100
        ax.add_patch(Rectangle((-30, -60), 60, 120, facecolor="#f4ede1", edgecolor="#aaaaaa", lw=.8))
        ax.axhline(0, color="#dddddd", lw=.6)
        ax.add_patch(Polygon(polygon, facecolor="white", edgecolor="#333333", lw=1.2, zorder=3))
        ax.annotate("", xy=target, xytext=source,
            arrowprops=dict(arrowstyle="->", color="#888888", lw=1), zorder=2)
        ax.add_patch(Circle(source, row["source_radius_m"]*100, facecolor=blue, edgecolor="white", lw=.6, zorder=4))
        failed = row["category"] == "full30_failed"
        label = "求解失败" if failed else f"速度 +{100*row['relative_velocity_change']:.2f}%"
        ax.set_title(f"seed {row['seed']}  |  {label}", fontsize=9, color=red if failed else "#222222")
        ax.set(xlim=(-33,33), ylim=(-63,63), xticks=(-30,0,30), yticks=(-60,0,60))
        ax.set_aspect("equal", adjustable="box")
        ax.tick_params(labelsize=8)
    fig.suptitle("竖直圆柱 → 白区：25 个困难场景的真实初始布局", fontsize=17, y=.985)
    fig.text(.5,.956,"24 个速度退化 + 1 个求解失败；逐场景对齐桌面中心，不改变两物体相对位置",ha="center",fontsize=10)
    fig.legend(handles=legend, loc="lower center", ncol=2, bbox_to_anchor=(.5,.011), fontsize=10, frameon=False)
    fig.supxlabel("桌面中心相对 X（cm；正向远离机械臂）", y=.073)
    fig.supylabel("桌面中心相对 Y（cm；俯视图向左为正）",x=.035)
    fig.subplots_adjust(top=.918,bottom=.115,left=.09,right=.98,hspace=.28,wspace=.20)
    for ext in ("png","pdf"):
        fig.savefig(output/f"upright_cylinder_selected_25.{ext}",bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fields = ("source_table_xy_cm", "target_table_xy_cm", "displacement_xy_cm")
    titles = ("圆柱初始中心", "白区初始中心", "相对位移：白区 − 圆柱")
    for index, (ax, field, title) in enumerate(zip(axes, fields, titles)):
        other = np.array([r[field] for r in rows if not r["selected"]])
        worse = [r for r in chosen if r["category"] == "full30_velocity_worse"]
        points = np.array([r[field] for r in worse])
        failure = next(r for r in chosen if r["category"] == "full30_failed")
        failed_point = np.array(failure[field])
        ax.scatter(other[:,0],other[:,1],s=10,c="#bbbbbb",alpha=.35,label="其他 836 个场景",rasterized=True)
        ax.scatter(points[:,0],points[:,1],s=40,c=orange,edgecolors="#444444",linewidths=.4,label="速度退化 24 例",zorder=3)
        ax.scatter(*failed_point,s=100,c=red,marker="x",linewidths=2,label="求解失败 1 例",zorder=4)
        for row in chosen:
            p=row[field]
            ax.annotate(str(row["seed"]),p,xytext=(3,3),textcoords="offset points",fontsize=7,
                color=red if row["category"] == "full30_failed" else "#4a3b1a")
        ax.axhline(0,color="#999999",lw=.7); ax.axvline(0,color="#999999",lw=.7)
        if index<2:
            ax.add_patch(Rectangle((-30,-60),60,120,facecolor="none",edgecolor="#888888",lw=1))
            ax.set(xlim=(-33,33),ylim=(-63,63))
        ax.set(title=title,xlabel="X（cm）",ylabel="Y（cm）")
        ax.set_aspect("equal",adjustable="box");ax.grid(alpha=.13)
    fig.suptitle("位置分布对照：困难 25 例 vs 同批其余 836 例",fontsize=16,y=1.02)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,bbox_to_anchor=(.5,-.02),frameon=False)
    fig.tight_layout(rect=(0,.06,1,.98))
    for ext in ("png","pdf"):
        fig.savefig(output/f"upright_cylinder_position_overview.{ext}",bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 12))
    ax.add_patch(Rectangle((-30,-60),60,120,facecolor="#f4ede1",edgecolor="#999999"))
    for row in chosen:
        source=np.array(row["source_table_xy_cm"])
        target=np.array(row["target_table_xy_cm"])
        failed=row["category"]=="full30_failed"
        ax.annotate("",xy=target,xytext=source,
            arrowprops=dict(arrowstyle="->",color=red if failed else "#aaaaaa",lw=.7),zorder=2)
        polygon=(np.array(row["target_polygon_world_m"])-row["table_center_world_xy_m"])*100
        ax.add_patch(Polygon(polygon,facecolor="white",edgecolor=red if failed else orange,lw=1.1,zorder=3))
        ax.add_patch(Circle(source,row["source_radius_m"]*100,facecolor=red if failed else blue,
                           edgecolor="white",lw=.6,zorder=4))
        for location,color in ((source,red if failed else blue),(target,red if failed else "#996100")):
            ax.annotate(str(row["seed"]),location,xytext=(6,6),textcoords="offset points",color=color,fontsize=8,zorder=5)
    ax.set(xlim=(-35,35),ylim=(-65,65),xlabel="桌面中心相对 X（cm）",ylabel="桌面中心相对 Y（cm）",
           title="竖直圆柱 → 白区：25 组初始布局叠加")
    ax.set_aspect("equal");ax.grid(alpha=.15)
    fig.tight_layout()
    for ext in ("png","pdf","svg"):
        fig.savefig(output/f"upright_cylinder_overlay_25.{ext}",bbox_inches="tight")
    plt.close(fig)


def render_fallback(payload, output):
    """Exact-coordinate SVG + Pillow fallback, without optional dependencies."""
    from PIL import Image, ImageDraw, ImageFont

    class Canvas:
        def __init__(self, width, height):
            self.im=Image.new("RGB",(width,height),"white")
            self.draw=ImageDraw.Draw(self.im)
            self.parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><rect width="100%" height="100%" fill="white"/>']
            self.fonts={}

        def text(self,x,y,text,size=20,color="#333333",anchor="middle"):
            if size not in self.fonts:
                self.fonts[size]=ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",size)
            self.draw.text((x,y),text,font=self.fonts[size],fill=color,
                anchor={"middle":"mm","start":"lm","end":"rm"}[anchor])
            self.parts.append(f'<text x="{x}" y="{y}" font-family="Noto Sans CJK SC,sans-serif" font-size="{size}" fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{html.escape(text)}</text>')

        def line(self,points,color="#999999",width=1):
            points=[tuple(p) for p in points]
            self.draw.line(points,fill=color,width=width)
            self.parts.append(f'<polyline points="{" ".join(f"{x},{y}" for x,y in points)}" fill="none" stroke="{color}" stroke-width="{width}"/>')

        def polygon(self,points,fill="white",stroke="#333333",width=2):
            points=[tuple(p) for p in points]
            self.draw.polygon(points,fill=fill)
            self.draw.line(points+[points[0]],fill=stroke,width=width)
            self.parts.append(f'<polygon points="{" ".join(f"{x},{y}" for x,y in points)}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

        def circle(self,x,y,r,fill,stroke="white",width=1):
            self.draw.ellipse((x-r,y-r,x+r,y+r),fill=fill,outline=stroke,width=width)
            self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')

        def arrow(self,start,end,color="#888888"):
            self.line([start,end],color,2)
            vector=np.array(end)-start
            norm=np.linalg.norm(vector)
            if norm>0:
                direction=vector/norm
                normal=np.array([-direction[1],direction[0]])
                back=np.array(end)-10*direction
                self.polygon([end,back+4*normal,back-4*normal],color,color,1)

        def save(self,path):
            self.im.save(path.with_suffix(".png"),dpi=(300,300))
            self.im.save(path.with_suffix(".pdf"),resolution=300)
            path.with_suffix(".svg").write_text("\n".join(self.parts)+"\n</svg>\n")

    blue, orange, red = "#0072B2", "#E69F00", "#D55E00"
    rows=payload["rows"]
    chosen=[r for r in rows if r["selected"]]
    c=Canvas(2000,2440)
    c.text(1000,45,"竖直圆柱 → 白区：25 个困难场景初始布局",36)
    c.text(1000,95,"24 个速度退化 + 1 个求解失败；逐场景对齐桌面中心，保留真实尺寸、朝向和相对位置",23)
    for i,row in enumerate(chosen):
        x0=35+(i%5)*390; y0=160+(i//5)*430
        cx=x0+190;cy=y0+220;scale=2.6
        def point(xy):return np.array((cx+xy[0]*scale,cy-xy[1]*scale))
        failed=row["category"]=="full30_failed"
        change="求解失败" if failed else f"速度 +{100*row['relative_velocity_change']:.2f}%"
        c.text(cx,y0+10,f"seed {row['seed']} | {change}",21,red if failed else "#222222")
        c.polygon([point(p) for p in [(-30,-60),(30,-60),(30,60),(-30,60)]],"#f4ede1","#999999",2)
        for yy in (-60,0,60):
            c.line([point((-30,yy)),point((30,yy))],"#d5d5d5",1)
            p=point((-30,yy));c.text(p[0]-9,p[1],str(yy),16,anchor="end")
        for xx in (-30,0,30):
            p=point((xx,-60));c.text(p[0],p[1]+16,str(xx),16)
        s=point(row["source_table_xy_cm"]);t=point(row["target_table_xy_cm"])
        c.arrow(s,t)
        polygon=(np.array(row["target_polygon_world_m"])-row["table_center_world_xy_m"])*100
        c.polygon([point(p) for p in polygon],"white","#333333",2)
        c.circle(*s,row["source_radius_m"]*100*scale,blue,"white",1)
    c.text(1000,2340,"蓝色圆：圆柱     白色矩形：目标区域     灰色箭头：圆柱 → 白区     红标题：求解失败",23)
    c.text(1000,2400,"坐标：桌面中心相对 X / Y（cm）；X 正向远离机械臂，Y 正向为机械臂左侧",22)
    c.save(output/"upright_cylinder_selected_25")

    c=Canvas(2150,900)
    c.text(1075,40,"位置分布对照：速度退化 24 例、求解失败 1 例 vs 其余 836 例",34)
    fields=("source_table_xy_cm","target_table_xy_cm","displacement_xy_cm")
    titles=("圆柱初始中心","白区初始中心","相对位移：白区 − 圆柱")
    failure=next(r for r in chosen if r["category"]=="full30_failed")
    severe={r["seed"] for r in sorted(
        (r for r in chosen if r["category"]=="full30_velocity_worse"),
        key=lambda r:-r["relative_velocity_change"])[:6]}
    for i,(field,title) in enumerate(zip(fields,titles)):
        cx=355+i*715;cy=430;scale=4.0 if i<2 else 2.1
        xmin,xmax,ymin,ymax=(-30,30,-60,60) if i<2 else (-60,60,-120,120)
        def point(xy):return np.array((cx+xy[0]*scale,cy-xy[1]*scale))
        c.text(cx,110,title,26)
        c.polygon([point(p) for p in [(xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)]],"#fafafa","#aaaaaa",2)
        for xx in (xmin,0,xmax):
            c.line([point((xx,ymin)),point((xx,ymax))],"#dddddd",1)
            p=point((xx,ymin));c.text(p[0],p[1]+22,str(xx),20)
        for yy in (ymin,0,ymax):
            c.line([point((xmin,yy)),point((xmax,yy))],"#dddddd",1)
            p=point((xmin,yy));c.text(p[0]-12,p[1],str(yy),20,anchor="end")
        for row in rows:
            if not row["selected"]:c.circle(*point(row[field]),3,"#d0d0d0","#d0d0d0",1)
        for row in chosen:
            p=point(row[field]);failed=row["category"]=="full30_failed"
            if failed:
                c.line([p+[-6,-6],p+[6,6]],red,3);c.line([p+[-6,6],p+[6,-6]],red,3)
            else:c.circle(*p,6,orange,"#765500",1)
            if failed or row["seed"] in severe:
                c.text(p[0]+8,p[1]-10,str(row["seed"]),16,red if failed else "#574517",anchor="start")
        c.text(cx,cy+scale*(-ymin)+57,"X（cm）",21)
        c.text(cx-scale*(-xmin)-55,cy,"Y",21)
    c.text(1075,770,f"灰点：其余 836 例    橙点：速度退化 24 例    红叉：求解失败（seed {failure['seed']}）",23)
    c.text(1075,815,"数字为 seed，仅标注退化最严重的 6 例和失败例；全部 seed 见逐例图。",21)
    c.text(1075,860,"前两图按每例桌面中心对齐；第三图与桌面平移无关。失败点没有速度退化指标。",21)
    c.save(output/"upright_cylinder_position_overview")

    c=Canvas(1300,1750)
    c.text(650,45,"竖直圆柱 → 白区：25 组初始布局叠加",36)
    c.text(650,95,"同一 seed 的圆柱和白区使用相同编号；按每例桌面中心对齐",23)
    cx,cy,scale=650,825,9.5
    def point(xy):return np.array((cx+xy[0]*scale,cy-xy[1]*scale))
    c.polygon([point(p) for p in [(-30,-60),(30,-60),(30,60),(-30,60)]],"#f4ede1","#999999",2)
    for xx in (-30,-20,-10,0,10,20,30):
        c.line([point((xx,-60)),point((xx,60))],"#dddddd",1)
        p=point((xx,-60));c.text(p[0],p[1]+25,str(xx),20)
    for yy in (-60,-40,-20,0,20,40,60):
        c.line([point((-30,yy)),point((30,yy))],"#dddddd",1)
        p=point((-30,yy));c.text(p[0]-12,p[1],str(yy),20,anchor="end")
    for row in chosen:
        c.arrow(point(row["source_table_xy_cm"]),point(row["target_table_xy_cm"]),
                red if row["category"]=="full30_failed" else "#bbbbbb")
    markers=[]
    for row in chosen:
        failed=row["category"]=="full30_failed"
        s,t=point(row["source_table_xy_cm"]),point(row["target_table_xy_cm"])
        polygon=(np.array(row["target_polygon_world_m"])-row["table_center_world_xy_m"])*100
        c.polygon([point(p) for p in polygon],"white",red if failed else orange,2)
        markers.append((row,s,t,failed))
    # Circles are drawn after every target so an overlapping target cannot
    # hide the initial position of another scene's cylinder.
    for row,s,t,failed in markers:
        c.circle(*s,row["source_radius_m"]*100*scale,red if failed else blue,"white",2)
    occupied=[]
    for row,s,t,failed in markers:
        for p,color,radius in ((s,red if failed else blue,row["source_radius_m"]*100*scale),
                               (t,red if failed else "#996100",32)):
            label=str(row["seed"])
            width=13*len(label)+8
            candidates=[]
            for distance in (radius+22,radius+42,radius+65,radius+90):
                for angle in (-np.pi/4,np.pi/4,3*np.pi/4,-3*np.pi/4,0,np.pi):
                    pos=p+distance*np.array((np.cos(angle),np.sin(angle)))
                    bounds=(pos[0]-width/2,pos[1]-14,pos[0]+width/2,pos[1]+14)
                    collision=sum(not(bounds[2]<b[0] or bounds[0]>b[2] or bounds[3]<b[1] or bounds[1]>b[3]) for b in occupied)
                    candidates.append((collision,distance,pos,bounds))
            _,distance,pos,bounds=min(candidates,key=lambda candidate:(candidate[0],candidate[1]))
            occupied.append(bounds)
            c.line([p,pos],"#bbbbbb",1)
            c.text(*pos,label,23,color)
    c.text(650,1455,"X（cm；正向远离机械臂）",23)
    c.text(190,825,"Y（cm）",23)
    c.text(650,1540,"蓝色圆：圆柱初始位置（真实半径）",26,blue)
    c.text(650,1590,"橙色边框白色区域：目标区（真实尺寸/朝向）",26,"#996100")
    c.text(650,1640,f"灰色箭头：圆柱 → 白区    红色：求解失败 seed {failure['seed']}",24)
    c.text(650,1700,"25 组独立场景的叠加示意，不表示同一场景内存在 25 个圆柱。",21)
    c.save(output/"upright_cylinder_overlay_25")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--extract-only",action="store_true")
    parser.add_argument("--render-only",action="store_true")
    args=parser.parse_args()
    if args.extract_only and args.render_only:parser.error("Choose only one stage")
    output=args.output or args.experiment/"figures_upright_cylinder_initial_layouts"
    output.mkdir(parents=True,exist_ok=True)
    path=output/"initial_layouts.json"
    payload=read(path) if args.render_only else extract(args.experiment)
    if not args.render_only:
        payload["descriptive_statistics"]=describe(payload["rows"])
        path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    if not args.extract_only:
        try:render(payload,output)
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":raise
            print("matplotlib unavailable: using exact SVG/Pillow fallback")
            render_fallback(payload,output)
    print(json.dumps(payload["selected_categories"],ensure_ascii=False))
    print(json.dumps(payload["descriptive_statistics"],ensure_ascii=False))


if __name__=="__main__":
    main()

"""Create static and inline 3D plots for the lying-cylinder PRE grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def _optimizer_success(point: dict) -> bool:
    return all(
        "terminated successfully" in status.lower()
        or "acceptable" in status.lower()
        for status in point["optimizer_status_counts"]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--inline-html", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.summary.read_text(encoding="utf-8"))
    points = source["points"]
    for point in points:
        point["task_success"] = bool(point.get("task_success", point["success"]))
        point["optimizer_success"] = _optimizer_success(point)
        point["success"] = bool(point["task_success"] and point["optimizer_success"])
        if not point["optimizer_success"]:
            point["termination_reason"] = "optimizer_failure"

    valid = [point for point in points if point["success"]]
    reference = min(valid, key=lambda point: (
        point["reduction_x_deg"] + point["reduction_y_deg"],
        max(point["reduction_x_deg"], point["reduction_y_deg"]),
        point["reduction_x_deg"],
    ))
    reference_velocity = float(reference["mean_joint_velocity_rad_s"])
    for point in points:
        velocity = point["mean_joint_velocity_rad_s"]
        point["velocity_change_rad_s"] = (
            None if velocity is None else float(velocity - reference_velocity)
        )
    best = min(valid, key=lambda point: point["mean_joint_velocity_rad_s"])
    nominal_change = float(source["nominal_velocity_rad_s"] - reference_velocity)
    analysis = {
        **{key: value for key, value in source.items()
           if key not in ("points", "best_successful_point")},
        "success_semantics": "task success AND every IPOPT result publishable",
        "successful_point_count": len(valid),
        "solver_failure_point_count": sum(
            not point["optimizer_success"] for point in points
        ),
        "task_failure_without_solver_failure_point_count": sum(
            point["optimizer_success"] and not point["task_success"]
            for point in points
        ),
        "reachable_reference_point": reference,
        "best_successful_point": best,
        "best_improvement_from_reference_rad_s": float(
            reference_velocity - best["mean_joint_velocity_rad_s"]
        ),
        "nominal_velocity_change_from_reference_rad_s": nominal_change,
        "points": points,
    }
    strict_path = args.summary.with_name("summary_solver_strict.json")
    strict_path.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    compact = [{
        "x": round(float(point["reduction_x_deg"]), 6),
        "y": round(float(point["reduction_y_deg"]), 6),
        "z": round(float(point["velocity_change_rad_s"]), 8),
        "v": round(float(point["mean_joint_velocity_rad_s"]), 8),
        "valid": bool(point["success"]),
        "task": bool(point["task_success"]),
        "solver": bool(point["optimizer_success"]),
    } for point in points]
    payload = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    root_id = "lying-cylinder-pre-grid"
    fragment = f'''<div id="{root_id}" style="width:100%;min-height:620px;position:relative;color:var(--foreground)">
  <div style="font:600 16px/1.3 system-ui;margin:0 0 8px">躺下圆柱 → 白色区域｜布局 1｜Panda PRE 有向容差</div>
  <div id="{root_id}-plot" style="width:100%;height:580px"></div>
</div>
<script src="https://cdn.jsdelivr.net/npm/plotly.js-dist-min@2.35.2/plotly.min.js"></script>
<script>
(() => {{
  const root = document.getElementById('{root_id}');
  const target = document.getElementById('{root_id}-plot');
  const rows = {payload};
  const xs = [...new Set(rows.map(d => d.x))].sort((a,b) => a-b);
  const ys = [...new Set(rows.map(d => d.y))].sort((a,b) => a-b);
  const byKey = new Map(rows.map(d => [`${{d.x}}|${{d.y}}`, d]));
  const surfaceZ = ys.map(y => xs.map(x => byKey.get(`${{x}}|${{y}}`).z));
  const valid = rows.filter(d => d.valid);
  const invalid = rows.filter(d => !d.valid);
  const reference = {json.dumps({"x": reference["reduction_x_deg"], "y": reference["reduction_y_deg"], "z": 0.0, "v": reference["mean_joint_velocity_rad_s"]})};
  const best = {json.dumps({"x": best["reduction_x_deg"], "y": best["reduction_y_deg"], "z": best["velocity_change_rad_s"], "v": best["mean_joint_velocity_rad_s"]})};
  const nominalZ = {nominal_change:.10f};
  const traces = [
    {{type:'surface',x:xs,y:ys,z:surfaceZ,opacity:0.58,colorscale:'Viridis',showscale:true,colorbar:{{title:'Δ速度<br>rad/s',len:0.58}},name:'记录到的指标曲面',hovertemplate:'Ry− 减少 %{{x:.2f}}°<br>Rx+ 减少 %{{y:.2f}}°<br>Δ速度 %{{z:.5f}} rad/s<extra></extra>'}},
    {{type:'scatter3d',mode:'markers',x:invalid.map(d=>d.x),y:invalid.map(d=>d.y),z:invalid.map(d=>d.z),marker:{{size:3,color:'#9ca3af',symbol:'x',opacity:0.45}},name:'不可达（任务或求解失败）',text:invalid.map(d=>`任务=${{d.task?'成功':'失败'}}；求解=${{d.solver?'成功':'失败'}}`),hovertemplate:'Ry− 减少 %{{x:.2f}}°<br>Rx+ 减少 %{{y:.2f}}°<br>Δ速度 %{{z:.5f}} rad/s<br>%{{text}}<extra></extra>'}},
    {{type:'scatter3d',mode:'markers',x:valid.map(d=>d.x),y:valid.map(d=>d.y),z:valid.map(d=>d.z),marker:{{size:5,color:'#10b981'}},name:'可达点',hovertemplate:'Ry− 减少 %{{x:.2f}}°<br>Rx+ 减少 %{{y:.2f}}°<br>Δ速度 %{{z:.5f}} rad/s<extra></extra>'}},
    {{type:'surface',x:xs,y:ys,z:ys.map(()=>xs.map(()=>nominalZ)),opacity:0.20,showscale:false,colorscale:[[0,'#f59e0b'],[1,'#f59e0b']],name:'名义轨迹',hovertemplate:`名义轨迹 Δ速度 ${{nominalZ.toFixed(5)}} rad/s<extra></extra>`}},
    {{type:'scatter3d',mode:'markers+text',x:[reference.x],y:[reference.y],z:[0],marker:{{size:7,color:'#2563eb',symbol:'diamond'}},text:['首个可达'],textposition:'top center',name:'首个可达参考点',hovertemplate:`参考速度 ${{reference.v.toFixed(5)}} rad/s<extra></extra>`}},
    {{type:'scatter3d',mode:'markers+text',x:[best.x],y:[best.y],z:[best.z],marker:{{size:9,color:'#ef4444',symbol:'diamond'}},text:['最优'],textposition:'top center',name:'最优点',hovertemplate:`最优速度 ${{best.v.toFixed(5)}} rad/s<br>Δ速度 ${{best.z.toFixed(5)}} rad/s<extra></extra>`}}
  ];
  const layout = {{margin:{{l:0,r:0,t:8,b:0}},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{{color:getComputedStyle(root).color,family:'system-ui'}},legend:{{orientation:'h',x:0,y:1.02}},scene:{{xaxis:{{title:'Ry− 上限减少量 (°)'}},yaxis:{{title:'Rx+ 上限减少量 (°)'}},zaxis:{{title:'平均关节速度变化 (rad/s)'}},camera:{{eye:{{x:1.45,y:-1.55,z:1.05}}}}}}}};
  Plotly.newPlot(target,traces,layout,{{responsive:true,displaylogo:false}});
}})();
</script>
'''
    args.inline_html.parent.mkdir(parents=True, exist_ok=True)
    args.inline_html.write_text(fragment, encoding="utf-8")
    print(json.dumps({
        "strict_summary": str(strict_path),
        "inline_html": str(args.inline_html),
        "valid_points": len(valid),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

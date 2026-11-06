"""Compare frozen original T1 predictions against measured 3-degree slices."""
import argparse
import json
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_custom_pre_truth_grid import OUTPUT
from benchmark_stage_joint_search import read, sha
from visualize_pre_bo_replay import vendor_d3_source

TEMPLATE=Path('visualizations/pre_truth_comparison.html')
RENDERER=Path('tasktol/teleop/templates/coupled_pre_grid.html')
D3=Path('visualizations/vendor/d3.v7.9.0.min.js')


def surface_item(kind,axes,values,mask,nominal,labels,fixed,qualified=None):
    points=[];valid=[];lookup={};ny=len(axes[1])
    for i,x in enumerate(axes[0]):
        for j,y in enumerate(axes[1]):
            index=i*ny+j;ok=mask[index] and values[index] is not None
            p=dict(x=x,y=y,v=values[index] if ok else None,z=values[index]-nominal if ok else None,
                success=bool(ok),qualified=bool(ok and (qualified is None or qualified[index])),
                index=[i,j],reason=('complete' if qualified is None or qualified[index] else 'clearance_rejected') if ok else 'optimizer_failure')
            points.append(p)
            if ok:
                lookup[(i,j)]=len(valid)
                valid.append(dict(p,relative=100*p['z']/abs(nominal)))
    mesh=dict(i=[],j=[],k=[])
    for i in range(len(axes[0])-1):
        for j in range(ny-1):
            corners=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
            if not all(c in lookup for c in corners):continue
            ids=[lookup[c] for c in corners]
            for triangle in ((ids[0],ids[1],ids[2]),(ids[0],ids[2],ids[3])):
                for k,v in zip(('i','j','k'),triangle):mesh[k].append(v)
    eligible=[p for p in valid if p['qualified']]
    best=min(eligible,key=lambda p:p['v']) if kind=='measured' and eligible else None
    return dict(id='truth-'+kind,kind=kind,axes=labels,points=points,mesh=mesh,xs=axes[0],ys=axes[1],fixed=fixed,
        metrics=[dict(key='velocity',label='速度',unit='rad/s',nominal=nominal,higher_is_better=False,points=valid,best=best)])


def speed_renderer(items):
    original=RENDERER.read_text();code=original[original.index('<style>'):]
    code=code.replace('@@ORBIT_CONTROLS@@',RENDERER.with_name('coupled_orbit_controls.js').read_text())
    code=code.replace('@@METRIC_SURFACES@@',RENDERER.with_name('coupled_metric_surfaces.js').read_text())
    code=code.replace('@@DATA@@',json.dumps(items,ensure_ascii=False,separators=(',',':')))
    # Adapt only comparison labels and synchronized camera/common z range.
    code=code.replace('const state={};','const state={};let sharedView=null;')
    code=code.replace('const view=state[item.id]={','const view=state[item.id]=sharedView||(sharedView={')
    code=code.replace('metricKeys:item.metrics.map(m=>m.key)};','metricKeys:item.metrics.map(m=>m.key)});')
    code=code.replace('bounds.z=display.bounds;','bounds.z=item.shared_z_bounds;')
    code=code.replace('()=>{tooltip.hidden=true;draw();}','()=>{tooltip.hidden=true;panels.forEach(p=>p.draw());}')
    code=code.replace('tooltip.hidden=true;draw();save();','tooltip.hidden=true;panels.forEach(p=>p.draw());save();')
    code=code.replace('for(const p of layer.points) objects.push',
        "for(const p of (item.kind==='prediction'?item.observed_points:layer.points)) objects.push")
    code=code.replace('Opt 10 Hz · 2° 网格 · 成功 ${valid.length}/${item.points.length}',
        '${item.kind===\'prediction\'?\'冻结GP预测\':\'3°完整实测\'} ${valid.length}/${item.points.length}')
    code=code.replace(' · 任务成功`',' · ${item.kind===\'prediction\'?\'GP均值，不是实测\':\'完整轨迹实测\'}`')
    return code


def render(output):
    manifest=read(output/'manifest.json');summary=read(output/'summary.json')
    if not summary['complete']:raise ValueError('Incomplete truth grid')
    for case in manifest['cases']:
        result=next(r for r in summary['cases'] if r['case']==case['case'])
        if sha(case['source_plot_path'])!=case['source_plot_sha256']:raise ValueError('Frozen model changed')
        points=result['points'];axes=case['axes'];prediction=case['prediction']
        observed=[p['observed_velocity_rad_s'] for p in points]
        labels=[case['labels'][i] for i in case['main']]
        items=[surface_item('prediction',axes,prediction['mean'],[True]*len(points),case['nominal_speed'],labels,'原26点模型；未加入枚举数据'),
            surface_item('measured',axes,observed,[p['trajectory_complete'] for p in points],case['nominal_speed'],labels,
                '求解失败留空；包括净空不合格的完整速度；最优仅合格点',[p['success'] for p in points])]
        items[0]['observed_points']=[dict(x=o['pre'][case['main'][0]],y=o['pre'][case['main'][1]],
            v=o['speed'],z=o['speed']-case['nominal_speed'],relative=100*(o['speed']/case['nominal_speed']-1))
            for o in case['bo_observations'] if o['speed'] is not None]
        zs=[0.]+[p['z'] for item in items for p in item['metrics'][0]['points']]+[p['z'] for p in items[0]['observed_points']]
        low,high=min(zs),max(zs);pad=max(.001,.08*(high-low))
        for item in items:item['shared_z_bounds']=[low-pad,high+pad]
        truth=dict(axes=axes,mean=observed,solver_probability=[float(p['trajectory_complete']) for p in points],
            clearance_mean_mm=[p['clearance_m']*1000 if p['trajectory_complete'] else None for p in points],ground_truth=True)
        grid_observations=[dict(query=i+1,pre=p['pre_caps_deg'],post=p['post_caps_deg'],speed=p['observed_velocity_rad_s'],
            complete=p['trajectory_complete'],qualified=p['success'],clearance_mm=truth['clearance_mean_mm'][i]) for i,p in enumerate(points)]
        common=dict(labels=case['labels'],main=case['main'],initial=0,frames=dict(before=[prediction,truth],after=[]))
        maps=dict(prediction=dict(common,initial=10,total=26,observations=case['bo_observations'],final=prediction),
            measured=dict(common,total=len(points),observations=grid_observations,final=truth))
        fixed='固定PRE：'+', '.join(f'{case["labels"][i]}={case["fixed_pre_caps_deg"][i]:.6f}°' for i in case['hidden'])
        fixed+='；POST=['+', '.join(f'{v:.6f}' for v in case['fixed_post_caps_deg'])+']°'
        payload=dict(title=case['title'].replace('PRE搜索','3°枚举与BO对比'),fixed=fixed,maps=maps)
        markup=TEMPLATE.read_text().replace('@@SPEED_RENDERER@@',speed_renderer(items))
        markup=markup.replace('@@D3@@',vendor_d3_source())
        markup=markup.replace('@@STATE@@',Path('visualizations/bo_replay_state.js').read_text())
        markup=markup.replace('@@MAPS@@',Path('visualizations/bo_prediction_maps.js').read_text())
        markup=markup.replace('@@COMPARISON@@',json.dumps(payload,ensure_ascii=False,separators=(',',':')))
        if len(markup.encode())>=1_000_000:raise ValueError('Comparison exceeds1MB')
        root=output/'cases'/case['case']
        (root/'truth-comparison.html').write_text(markup)
        write_json(root/'visualization_provenance.json',dict(source_model_sha256=case['source_plot_sha256'],
            grid_summary_sha256=sha(root/'summary.json'),model_refit=False,bo_unchanged=True,
            renderer_sha256=sha(RENDERER),comparison_template_sha256=sha(TEMPLATE)))
        print(json.dumps(dict(case=case['case'],output=str(root/'truth-comparison.html'),bytes=len(markup.encode()))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=OUTPUT)
    args=parser.parse_args();render(args.output.resolve())

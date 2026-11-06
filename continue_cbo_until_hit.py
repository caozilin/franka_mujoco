"""First-hit diagnostic for a known finite-grid optimum, not a BO stop rule.

Each next query uses the untouched author acquisition and only past outcomes.
The full grid is assessed after ask/tell, solely to count first exact hit.
"""
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import pack, unpack
from benchmark_post_then_pre_clearance import immutable_json
from benchmark_stage_joint_search import read, sha
from inspect_cbo_trace32 import continue_trace

SOURCE=Path('analysis_results/cbo_trace32_inspection_20261009/geometry_plate_ball/layout_02/a_001/search.json')
CASE_ROOT=Path('analysis_results/post_then_pre_clearance_kinematic_20261009/cases/geometry_plate_ball/layout_02')
OUTPUT=Path('analysis_results/cbo_first_hit_inspection_20261009/geometry_plate_ball/layout_02/a_001')


def first_hit(source,case_root,output):
    prior=unpack(read(source)['state'])
    before=len(prior['observations'])
    summary=read(case_root/'search_summary.json')
    ceiling=summary['pre_design']['grid_point_count']
    immutable_json(output/'manifest.json',dict(source=str(source.resolve()),source_sha256=sha(source),
        summary_sha256=sha(case_root/'search_summary.json'),starting_queries=before,maximum_queries=ceiling,
        code_sha256={p:sha(p) for p in (__file__,'inspect_cbo_trace32.py','benchmark_paper_cbo.py','benchmark_paper_cbo_clearance_only.py')},
        termination='diagnostic first exact hit, reference only assessed after each ordinary ask/tell',
        new_backend_calls=0))
    checkpoint=source
    for budget in range(before+1,ceiling+1):
        root=output/f'through_{budget:03d}'
        result=continue_trace(checkpoint,case_root,root,budget=budget)
        obs=result['observations']
        if obs[:before]!=prior['observations'] or result['normalization']!=prior['objective_normalization']:
            raise ValueError('Changed original prefix or objective scale')
        if len(obs)!=budget:
            raise ValueError('Invalid distinct query count')
        checkpoint=root/'search.json'
        print(dict(query=budget,caps_deg=obs[-1]['pre_caps_deg'],success=obs[-1]['success'],
            velocity=obs[-1]['velocity_rad_s'],exact=result['scores'][str(budget)]['exact']),flush=True)
        if result['scores'][str(budget)]['exact']:
            first=next(i+1 for i,o in enumerate(obs) if o['success'] and abs(o['velocity_rad_s']-result['optimum'])<=1e-9)
            final=dict(complete=True,case=result['case'],search_seed=result['search_seed'],arm=result['arm'],repeat=result['repeat'],
                starting_queries=before,first_exact_query=first,additional_queries=budget-before,
                domain_size=ceiling,maximum_distinct_queries=ceiling,optimum=result['optimum'],
                chosen_optimum=obs[first-1],continuation_observations=obs[before:],new_backend_calls=0,
                report=str((root/'report_zh.md').resolve()),checkpoint=str(checkpoint.resolve()),
                all_original_state_prefix_preserved=True)
            write_json(output/'result.json',final)
            return final
    raise ValueError('Exhausted grid without exact hit; reference or trace inconsistent')


if __name__=='__main__':
    print(first_hit(SOURCE,CASE_ROOT,OUTPUT),flush=True)

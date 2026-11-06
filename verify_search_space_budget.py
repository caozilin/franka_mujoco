"""Verify budget pairing, source prefixes, complete feedback and fixed ceilings."""
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import unpack
from benchmark_search_space_budget import OUTPUT, optimum_and_initial, reached
from benchmark_stage_joint_search import read, sha


def verify(output=OUTPUT):
    manifest=read(output/'manifest.json')
    checked_queries=0
    a_prefixes=0
    corrected_prefixes=0
    for case in manifest['cases']:
        rows=read(output/'reference'/case['case']/'grid_points.json')['points']
        optimum,initial=optimum_and_initial(rows,case['initial_caps_deg'])
        assert optimum==case['optimum'] and initial==case['initial_velocity']
        assert not reached(initial,optimum,0)
        for repeat in range(3):
            anchors=[]
            for arm in ('a','t1'):
                saved=read(output/'search'/case['case']/f'{arm}_{repeat:03d}.json')
                state=unpack(saved['state'])
                observations=state['observations']
                assert len(observations)==min(40,len(rows))
                assert len({o['index'] for o in observations})==len(observations)
                assert [o['pre_caps_deg'] for o in observations[:case['initial_count']]]==case['initial_caps_deg']
                anchors.append(state['objective_normalization'])
                for o in observations:
                    truth=rows[o['index']]
                    for key in ('success','velocity_rad_s','pre_caps_deg','post_caps_deg',
                                'trajectory_complete','observed_velocity_rad_s','minimum_clearance_m'):
                        assert o[key]==truth[key], (case['case'],arm,repeat,key)
                    assert sha(truth['raw_trial_path'])==truth['raw_trial_sha256']
                    checked_queries+=1
                if arm=='a':
                    source=unpack(read(Path(case['root'])/'pre/search'/f'a_{repeat:03d}.json')['state'])
                    n=min(16,len(source['observations']))
                    assert [o['index'] for o in observations[:n]]==[o['index'] for o in source['observations'][:n]]
                    assert state['objective_normalization']==source['objective_normalization']
                    assert state['diagnostics'][:len(source['diagnostics'])]==source['diagnostics']
                    a_prefixes+=1
                prior=case['prior_checkpoints'].get(f'{arm}_{repeat}')
                if prior:
                    assert sha(prior['path'])==prior['sha256']
                    source=unpack(read(prior['path'])['state'])
                    assert observations[:len(source['observations'])]==source['observations']
                    corrected_prefixes+=1
            assert anchors[0]==anchors[1], (case['case'],repeat,'unpaired objective anchors')
    result=dict(complete=True, checked_queries=checked_queries,
        unchanged_ordinary_prefixes=a_prefixes, unchanged_corrected_prefixes=corrected_prefixes,
        all_initial_exact_optima_excluded=True, all_pair_normalizations_identical=True,
        exact_stopping_used=False, verification_code_sha256=sha(__file__),
        manifest_sha256=sha(output/'manifest.json'))
    write_json(output/'verification.json',result)
    return result


if __name__=='__main__':
    print(verify())

import json
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
from benchmark_passive_frame_drift import acute_vertical_angle_deg, witness_nominals, endpoint_heading_bound_deg, delta_deg
from tasktol.geometry import rotation_matrix,rotation_vector,rotation_from_tolerance_coordinates,rotation_tolerance_coordinates
from tasktol.tolerance.frame import box_tolerance_frame
from tasktol.tolerance.boundary_governor import govern_rotation_box


def evaluate(x, minimum, detail=False):
    theta=x[0]
    before=np.radians(x[1:4])
    nominal0=witness_nominals(theta,0.)[0]
    frame0=box_tolerance_frame(nominal0)
    actual0=rotation_from_tolerance_coordinates(nominal0,frame0,before)
    v=np.asarray(x[4:7]);v=v/max(1.,np.linalg.norm(v))*np.radians(4.5)
    nominal1=rotation_matrix(v)@nominal0
    theta1=float(acute_vertical_angle_deg(nominal1))
    if theta1 < minimum - 1.e-8:
        return 1000.+minimum-theta1
    g=govern_rotation_box(actual0,nominal1,box_tolerance_frame(nominal1),np.zeros(3),np.zeros(3),np.radians(3.))
    difference=delta_deg(g.witness_coordinates,before)
    value=float(np.max(np.abs(difference)))
    if not detail:return -value
    return {'minimum_angle_deg':minimum,'initial_angle_deg':theta,'next_angle_deg':theta1,
            'before_deg':np.degrees(before).tolist(),'after_deg':np.degrees(g.witness_coordinates).tolist(),
            'max_coordinate_change_deg':value,'command_step_deg':float(np.degrees(np.linalg.norm(rotation_vector(g.witness_rotation@actual0.T)))),
            'nominal_step_deg':float(np.degrees(np.linalg.norm(v))), 'nominal_rotvec_deg':np.degrees(v).tolist(),
            'nominal0':nominal0.tolist(),'nominal1':nominal1.tolist(),'anchor':actual0.tolist(),'witness':g.witness_rotation.tolist()}

records=[]
for theta in (90.,67.09899087144909,10.,2.):
    bounds=[(theta,90.)]+[(-30.,30.)]*3+[(-1.,1.)]*3
    if theta==90.:bounds[4:6]=[(0.,0.),(0.,0.)]
    result=differential_evolution(evaluate,bounds,args=(theta,),rng=20261023,
                                  maxiter=160,popsize=10,tol=1.e-7,polish=True)
    record=evaluate(result.x,theta,True)
    assert record['command_step_deg']<3.000001
    records.append(record)
    print(json.dumps({k:v for k,v in record.items() if k not in ('nominal0','nominal1','anchor','witness')}),flush=True)
# Continuous conservative bound for any capped command, not only this witness.
b=np.radians(30.)
gamma=np.arccos(np.cos(b)**2)
for record in records[:2]:
    heading=np.radians(endpoint_heading_bound_deg(record['minimum_angle_deg'],4.5))
    chart=4.*np.arcsin(np.sin(heading/2.)*np.sin(gamma/2.))
    total=np.radians(3.+4.5)+chart
    record['continuous_coordinate_bound_deg']=float(np.degrees(total)/np.cos(b+total))
output=Path('analysis_results/tolerance_boundary_governor_v2_20261023/combined_frame_budget.json')
output.write_text(json.dumps({'configuration':{'initial_release_cube_deg':30.,'command_step_cap_deg':3.,'nominal_step_budget_deg':4.5,
    'latest_bounds_deg':0.,'method':'differential_evolution geometric governor-witness search; numerical lower bounds, not global maxima'},'records':records},indent=2)+'\n')

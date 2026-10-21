import numpy as np
import pytest

from benchmark_paper_cbo import pack,unpack
from continuous_split_joint_t1_search import ContinuousSplitJointT1Search,pre_post_peaks,scalarized_prediction
from tests.test_continuous_t1_search import INITIAL,MAXIMUM,observe


def make(state=None):
    return ContinuousSplitJointT1Search(MAXIMUM,123,initial_caps=INITIAL,state=state,
        velocity_reference_rad_s=.3,release_weight=.03,burnin=2,mcmc_iters=2,
        sobol_points=32,restarts=2,optimizer_maxiter=20)


def feedback(caps):
    row = observe(caps)
    row.update(pre_peak_release_deg=2+.4*caps[0],post_peak_release_deg=8+.2*caps[1])
    row['rotation_release_deg'] = row['pre_peak_release_deg']+row['post_peak_release_deg']
    return row


def run(search,count):
    while len(search.state['observations'])<count:
        caps = search.ask();search.tell_outcome(caps,feedback(caps))
    return search


def test_pre_post_metric_is_sum_of_two_peaks_and_never_partial():
    angular = dict(trajectory_complete=True,sampling_stride=1,subtasks=[dict(
        pregrasp=dict(samples=3,peak_angle_deg=10),postgrasp=dict(samples=4,peak_angle_deg=20))])
    assert pre_post_peaks(angular,True)==dict(pre_peak_release_deg=10,post_peak_release_deg=20,rotation_release_deg=30)
    assert pre_post_peaks(angular,False)['rotation_release_deg'] is None
    angular['sampling_stride']=2
    with pytest.raises(ValueError):pre_post_peaks(angular,True)


def test_independent_gaussian_scalarization_variance_and_gradients():
    def velocity(x,grad):
        mean=.2+x[:,0]*.1;var=.01+x[:,0]*.02
        if grad:return mean,var,np.full_like(x,.1),np.full_like(x,.02)
        return mean,var
    def release(x,grad):
        mean=10+x[:,0]*2;var=4+x[:,0]*3
        if grad:return mean,var,np.full_like(x,2),np.full_like(x,3)
        return mean,var
    point=np.array([[.3]])
    mu,var,gmu,gvar=scalarized_prediction(velocity,release,point,reference=.3,weight=.03,grad=True)
    assert mu[0]==pytest.approx(.23/.3+.001*10.6)
    assert var[0]==pytest.approx(.016/.3**2+.001**2*4.9)
    assert gmu[0,0]==pytest.approx(.1/.3+.001*2)
    assert gvar[0,0]==pytest.approx(.02/.3**2+.001**2*3)
    # This is the distribution of weighted sums, not a sum of separate EIs.
    rng=np.random.RandomState(9)
    samples=rng.normal(.23,np.sqrt(.016),200000)/.3+.001*rng.normal(10.6,np.sqrt(4.9),200000)
    assert abs(samples.mean()-mu[0])<.005
    assert abs(samples.var()-var[0])<.005


def test_composite_cei_gradient_and_failure_observations():
    search=run(make(),4);evaluate,d=search.fit_acquisition()
    point=np.array([.31,.47]);h=1e-6
    value,grad=evaluate(point,True)
    numeric=[(evaluate(point+np.eye(2)[i]*h)[0]-evaluate(point-np.eye(2)[i]*h)[0])/(2*h) for i in range(2)]
    np.testing.assert_allclose(grad[0],numeric,rtol=3e-4,atol=1e-6)
    np.testing.assert_allclose(value,evaluate(point),rtol=1e-10,atol=1e-12)
    assert d['velocity_indices']==d['release_indices']==d['objective_indices']
    assert d['added_clearance_indices']
    for r in search.state['observations']:
        if not r['success']:assert r['observed_joint_score'] is not None and r['joint_score'] is None
    before=pack(search.state['model_rng']);evaluate([[.4,.6]])
    assert before==pack(search.state['model_rng'])


def test_split_search_resume_is_exact_and_global_rng_is_unchanged():
    before=pack(np.random.get_state())
    whole=run(make(),6);partial=run(make(),5);resumed=run(make(unpack(pack(partial.state))),6)
    assert pack(whole.state)==pack(resumed.state)
    assert pack(np.random.get_state())==before
    bad=feedback(INITIAL[0]);bad['rotation_release_deg']+=1
    s=make();caps=s.ask()
    with pytest.raises(ValueError,match='PRE peak'):s.tell_outcome(caps,bad)

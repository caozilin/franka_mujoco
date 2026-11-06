from benchmark_custom_sequential_t1 import custom_spec, declared_maximum


def test_declared_full30_domain_not_historical_peak_box():
    assert declared_maximum([0,1,1])==[0.,0.,30.,30.,30.,30.]
    assert declared_maximum([0,0,1])==[0.,0.,0.,0.,30.,30.]


def test_saved_layout_kept_exact_with_current_shared_generator_settings(tmp_path):
    case=dict(runtime_scene='scene',runtime_task='task',robot='panda',seed=0,variant_index=0)
    spec=custom_spec(case,tmp_path/'layout.json')
    assert spec.custom_layout_path==str(tmp_path/'layout.json')
    assert spec.environment_randomization_probability==0.
    assert spec.execution_mode=='kinematic' and spec.kinematic_sampling_stride==1
    assert spec.sqp_loss_weights==(1.,0.,1.) and spec.ipopt_max_iterations==20
    assert spec.kinematic_continue_after_table_contact

from benchmark_ema_l2_weight_sweep import TASKS, WEIGHTS, METRICS, base_spec, dump, read, summarize


def test_ema_l2_protocol_scans_only_the_ema_weight_on_bottle_tasks():
    assert set(TASKS)=={"adjust_cylindrical_bottle","adjust_rectangular_bottle"}
    assert WEIGHTS==(0,1,10,100)
    for task in TASKS:
        spec=base_spec(task,7)
        assert spec.seed==spec.environment_seed==7
        assert spec.environment_randomization_probability==1
        assert spec.execution_mode=="kinematic" and not spec.kinematic_check_table_collisions
        assert spec.sqp_symmetric_limits_deg==(30,30,30)
        assert spec.sqp_loss_weights==(1,0,0)
        assert spec.sqp_squared_acceleration_weight==0
        assert spec.sqp_loss_profile=="delta_q_squared_only"
        assert spec.ipopt_max_iterations==20 and spec.sqp_max_time_s==0


def test_failed_prefix_is_preserved_but_not_used_for_paired_statistics(tmp_path):
    task=next(iter(TASKS))
    dump(tmp_path/"manifest.json",dict(cases=[(task,s) for s in (0,1)]))
    for seed in (0,1):
        for w in WEIGHTS:
            complete=not (seed==1 and w==100)
            dump(tmp_path/"raw"/task/f"seed_{seed:02d}"/f"ema_{w:g}.json",dict(
                task_id=task,seed=seed,ema_weight=w,trajectory_complete=complete,
                failure_kind=None if complete else "optimizer_failure",
                result=dict(trajectory_kinematics={m:1+10*seed+w for m in METRICS})))
    assert summarize(tmp_path)==dict(records=8,complete=7,failed=1,common_complete_cases=1)
    data=read(tmp_path/"summary.json")
    common=[r for r in data["paired"] if r["task_id"]=="overall" and r["scope"]=="all_weights_complete"]
    assert all(r["cases"]==1 and r[METRICS[0]+"_baseline_mean"]==1 for r in common)
    assert all(r[METRICS[0]+"_mean"]==1+r["ema_weight"] for r in common)
    assert len(read(tmp_path/"failures.json"))==1

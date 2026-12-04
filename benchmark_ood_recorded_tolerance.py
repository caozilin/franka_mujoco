"""Custom spatial OOD data -> DSP16 labels -> expert videos -> offline joint13.

Only orchestration lives here. Collection, kinematic annotation, video decoding,
OpenPI transport and service lifecycle use the project's existing backends.
No predicted model action is ever submitted to a simulator.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import replace
from datetime import datetime, timezone
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ["TASKTOL_NOMINAL_CANDIDATE_WORKERS"] = "1"
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import collect_franka_nominal as nominal
import label_franka_nominal_dsp as annotation
from tasktol.data.collector import CollectionConfig, _collect_episode
from tasktol.data.tolerance_labels import load_rotation_tolerance, write_tolerance_labels

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "analysis_results/joint13_spatial_ood_recorded_20261116"
TRAINING = ROOT / "datasets/franka_nominal80_tolerance20"
TASKS = ("geometry_plate_ball", "geometry_plate_box_upright_stable",
         "geometry_plate_cylinder_lying", "cylinder_to_narrow_box", "close_handle_pot_lid")
MODEL = "pi05_tasktol_mix20_joint32_nostate_4xloss_3gpu_bs36_40k"
OPENPI = ROOT.parent / "openpi"
CHECKPOINT = OPENPI / "checkpoints" / MODEL / "TaskTol_mix20_joint13_4xActionLoss_NoState_LoRA_3gpu_bs36_40k_20261029/40000"
ASSET = "caozilin/franka_nominal80_tolerance20_potpost001_dsp16_20261027"
BASE_FILES = ("trajectory.json", "main_rgb.mp4", "wrist_rgb.mp4")


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    annotation.write(path, value)


def source_hashes():
    paths = [Path(__file__), ROOT / "tasktol/data/collector.py",
             ROOT / "label_franka_nominal_dsp.py", ROOT / "uv.lock",
             *sorted((ROOT / "tasktol/counterfactual").glob("*.py")),
             *sorted((ROOT / "tasktol/control").rglob("*.py"))]
    return {str(p.relative_to(ROOT)): annotation.sha(p) for p in paths}


def spatial_metrics(feature, reference, hulls):
    """Euclidean distances in metres; role marginals and joint arrangement."""
    feature = np.asarray(feature).reshape(2, 2)
    distances = np.linalg.norm(reference-feature, axis=2).min(axis=0)
    outside = [bool(np.max(h.equations[:, :2] @ xy + h.equations[:, 2]) > 1e-8)
               for h, xy in zip(hulls, feature)]
    joint = float(np.linalg.norm(reference.reshape(-1, 4)-feature.ravel(), axis=1).min())
    return dict(target_nn_m=float(distances[0]), object_nn_m=float(distances[1]),
        joint_nn_m=joint, target_outside_training_hull=outside[0],
        object_outside_training_hull=outside[1], both_outside=all(outside),
        score=float(2*min(distances)+sum(distances)+0.5*joint+0.1*sum(outside)))


def plan(output, candidates=64):
    import mujoco
    from scipy.spatial import ConvexHull
    from tasktol.simulation.loader import load_scene_model
    from tasktol.simulation.scenes import SceneManager
    from tasktol.simulation.layouts import capture_custom_layout, save_custom_layout
    from tasktol.simulation.randomization.objects import ObjectLayoutRandomizer
    from tasktol.simulation.robot import find_handles, set_home
    from tasktol.tasks.catalog import pot_lid_task_variant_index
    path = output / "plan.json"
    if path.exists():
        return annotation.read(path)
    output.mkdir(parents=True, exist_ok=True)
    jobs, training_audit = [], []
    registry = {j.task.task_id: j for j in nominal.collection_jobs(TRAINING, 100, TASKS)}
    for task_index, task_id in enumerate(TASKS):
        task = registry[task_id]
        manifest = annotation.read(task.output_dir / "manifest.json")
        source_rows, features, seeds = [], [], set()
        for entry in manifest["episodes"]:
            p = task.output_dir / entry["path"] / "trajectory.json"
            document = annotation.read(p)
            placements = document["episode"]["domain_randomization"]["object_layout"]["placements"]
            assert len(placements) == 2
            features.append([x["anchor_xy_m"] for x in placements])
            seeds.add(entry["seed"])
            source_rows.append(dict(path=str(p), sha256=annotation.sha(p), seed=entry["seed"]))
        reference = np.asarray(features)
        hulls = [ConvexHull(reference[:, i]) for i in range(2)]
        sample_document = annotation.read(Path(source_rows[0]["path"]))
        variant = annotation.variant_index(task.scene.runtime_scene, sample_document,
                         pot_lid_task_variant_index(task.task.runtime_task))
        model = load_scene_model(task.scene.runtime_scene, "panda")
        data = mujoco.MjData(model)
        set_home(model, data, find_handles(model))
        manager = SceneManager(model, loaded_scene=task.scene.runtime_scene)
        manager.activate(data, task.scene.runtime_scene)
        randomizer = ObjectLayoutRandomizer(model, manager)
        randomizer.apply(data, -1, variant_index=variant)
        templates = randomizer._groups(data)
        assert len(templates) == 2
        # Match the source's semantic role order, independent of footprint sort.
        role_names = [set(x["bodies"]) for x in sample_document["episode"]["domain_randomization"]["object_layout"]["placements"]]
        templates = sorted(templates, key=lambda g: next(i for i,names in enumerate(role_names)
                           if {m.body_name for m in g.members} == names))
        bounds, _ = randomizer._table_bounds(data)
        rng = np.random.default_rng(20261116+task_index)
        proposals = []
        for _ in range(70000):
            anchors = np.column_stack((rng.uniform(bounds[0,0]+.02,bounds[0,1]-.02,2),
                                       rng.uniform(bounds[1,0]+.02,bounds[1,1]-.02,2)))
            yaws = rng.uniform(-np.pi,np.pi,2)
            footprints = [randomizer._rotate(g.footprint_local,yaw)+xy
                          for g,xy,yaw in zip(templates,anchors,yaws)]
            # Expand beyond the training initializer's 0.75m conservative
            # reach envelope while retaining tabletop support and separation.
            if not all(randomizer._valid_footprint(f,bounds,.84,footprints[:i])
                       for i,f in enumerate(footprints)):
                continue
            metrics = spatial_metrics(anchors, reference, hulls)
            if not (metrics["target_outside_training_hull"] or metrics["object_outside_training_hull"]):
                continue
            proposals.append((metrics["score"],anchors,yaws,metrics))
        proposals.sort(key=lambda x:x[0],reverse=True)
        chosen = []
        for _,anchors,yaws,metrics in proposals:
            if any(np.linalg.norm(anchors-a) < .09 for a in chosen):
                continue
            rank = len(chosen)
            seed = 100000+task_index*10000+rank
            assert seed not in seeds
            for group,xy,yaw in zip(templates,anchors,yaws):
                randomizer._apply_group(data,group,xy,yaw)
            mujoco.mj_forward(model,data)
            layout = capture_custom_layout(manager,data,robot="panda",source_seed=seed)
            layout_path = output / "layouts" / task_id / f"candidate_{rank:03d}.json"
            layout_path.parent.mkdir(parents=True,exist_ok=True)
            save_custom_layout(layout_path,layout)
            jobs.append(dict(case_id=f"{task_id}/candidate_{rank:03d}", task=task_id,
                rank=rank, seed=seed, scene=task.scene.runtime_scene, runtime_task=task.task.runtime_task,
                instruction=task.task.instructions[0], layout=str(layout_path),
                layout_sha256=annotation.sha(layout_path), variant_index=layout.variant_index,
                anchors_xy_m=anchors.tolist(), ood=metrics, training_seeds=sorted(seeds)))
            chosen.append(anchors)
            if len(chosen) == candidates:
                break
        assert len(chosen) >= 10, (task_id,len(chosen))
        training_audit.append(dict(task=task_id, episodes=source_rows, roles=role_names and [sorted(x) for x in role_names],
            xy_min=reference.min(0).tolist(),xy_max=reference.max(0).tolist(),
            reference_features_m=reference.tolist(), proposals=len(proposals),candidates=len(chosen)))
        print(json.dumps(dict(event="planned",task=task_id,candidates=len(chosen),best=jobs[-len(chosen)]["ood"])),flush=True)
    request = dict(tasks=list(TASKS), per_task=10, candidates_per_task=candidates,
        model=MODEL, checkpoint=str(CHECKPOINT), asset_id=ASSET,
        chain="custom_layout -> canonical nominal collector -> exact recorded-action DSP initial+16 -> canonical tolerance collector -> video-only OpenPI inference",
        domain_randomization_probability=0., seed_role="provenance/goal-perturbation only; explicit poses replace seed layout",
        sampling="XY custom proposals, footprint support and separation, outside empirical training hull, greedy spatial diversity, descending pre-model novelty score",
        annotation=dict(extra=16,profile="dsp",fit_maxiter=100,sobol_points=1024,restarts=8,
            optimizer_maxiter=100,clearance_m=.005,clearance_strict=False,seed=20261116),
        replan_steps=10, full_horizon=16, controller_frequency_hz=10,
        created_utc=datetime.now(timezone.utc).isoformat(),code_sha256=source_hashes(),jobs=jobs)
    save(output/"training_position_reference.json",training_audit)
    save(path,request)
    return request


def case_dir(output, job):
    return Path(output)/"cases"/job["case_id"]


def record_case(output, job, condition="nominal", caps=None):
    root = case_dir(output,job)
    status = root/f"{condition}_status.json"
    if status.exists():
        return annotation.read(status)
    assert annotation.sha(Path(job["layout"])) == job["layout_sha256"]
    cfg = CollectionConfig(scene=job["scene"],task=job["runtime_task"],output_dir=root/condition,
        batch_size=1,mode="append",workers=1,maximum_frames=10000,width=640,height=480,
        environment_randomization_probability=0.,custom_layout_path=Path(job["layout"]),
        subtask_rotation_tolerance_rad=None if caps is None else tuple(caps))
    start = time.monotonic()
    try:
        result = _collect_episode(cfg,0,job["seed"],0,job["instruction"])
        result.update(episode=str(cfg.output_dir/result["path"]),seconds=time.monotonic()-start,
                      case_id=job["case_id"],condition=condition)
        save(status,result)
        return result
    except Exception as error:
        result=dict(case_id=job["case_id"],success=False,condition=condition,error=repr(error),
                    traceback=traceback.format_exc(),seconds=time.monotonic()-start)
        save(status,result)
        return result


def collect(output, request, workers):
    selected_path=output/"selection.json"
    if selected_path.exists():
        return annotation.read(selected_path)
    # Round-robin task batches; candidates never depend on model predictions.
    selected={t:[] for t in TASKS}
    attempts=[]
    ctx=multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers,mp_context=ctx) as pool:
        for rank in range(request["candidates_per_task"]):
            batch=[j for j in request["jobs"] if j["rank"]==rank and len(selected[j["task"]])<10]
            if not batch:break
            futures={pool.submit(record_case,output,j):j for j in batch}
            while futures:
                done,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
                for future in done:
                    job=futures.pop(future)
                    result=future.result()
                    attempts.append(result)
                    if result["success"]:selected[job["task"]].append(job)
                    print(json.dumps(dict(event="nominal",case=job["case_id"],success=result["success"],
                        selected={t:len(v) for t,v in selected.items()},reason=result.get("termination_reason",result.get("error")))),flush=True)
                    save(output/"collection_progress.json",dict(selected=selected,attempts=attempts))
    result=dict(complete=all(len(v)==10 for v in selected.values()),selected=selected,attempts=attempts,
        selection="first ten nominal-task-success layouts in frozen descending OOD ranking; failures retained; no model filtering")
    save(selected_path,result)
    return result


def annotate_case(output, request, job):
    import torch
    from threadpoolctl import threadpool_limits
    import botorch_joint_search as engine
    from recover_dsp_random_fit import retry_factory
    root=case_dir(output,job)
    status=root/"annotation_status.json"
    if status.exists():return annotation.read(status)
    torch.set_num_threads(1)
    nominal_status=annotation.read(root/"nominal_status.json")
    episode=Path(nominal_status["episode"])
    document=annotation.read(episode/"trajectory.json")
    groups,aliases=annotation.split_recorded_subtasks(document,1)
    spec=replace(annotation.base_spec(dict(task=job["task"],seed=job["seed"]),document),
        custom_layout_path=job["layout"],scene_variant_index=job["variant_index"])
    identity=dict(job=job,source_environment=document["episode"]["domain_randomization"],
                  trajectory_sha256=annotation.sha(episode/"trajectory.json"))
    settings=dict(request["annotation"],search_seed=annotation.stable_seed(20261116,job["task"],job["seed"],0))
    trace=[]
    started=time.monotonic()
    try:
        with threadpool_limits(limits=1),patch("mujoco.mj_step",side_effect=AssertionError("No physics in label search")),patch.object(engine,"fit_gpytorch_mll",retry_factory(engine.fit_gpytorch_mll,trace)):
            report=annotation.search_subtask(root/"search/subtask_00",spec,groups[0],None,settings,identity)
        best=report["best"]
        if best:
            caps=np.radians([best["actual_pre_caps_deg"],best["actual_post_caps_deg"]])
            labels=[dict(subtask_index=int(i),pregrasp=caps[0].tolist(),postgrasp=caps[1].tolist()) for i in aliases]
            source=dict(method="spatial OOD exact recorded nominal DSP initialization+16",label_policy=annotation.SEARCH_SOLUTION_LABEL_POLICY,
                observed_to_semantic_subtask=aliases,additional_queries_per_subtask=16,
                selected_trials=[dict(path=best["raw_trial_path"],sha256=best["raw_trial_sha256"])],
                custom_layout_sha256=job["layout_sha256"],request_sha256=annotation.sha(output/"plan.json"))
            if not (episode/"tolerance_labels.json").exists():
                write_tolerance_labels(episode,labels,expected_trajectory_sha256=identity["trajectory_sha256"],source=source)
            load_rotation_tolerance(episode)
        result=dict(case_id=job["case_id"],labeled=bool(best),seconds=time.monotonic()-started,
            caps_rad=None if not best else [caps.tolist()],best=best,aliases=aliases,fit_attempts=trace)
        save(status,result)
        return result
    except Exception as error:
        save(root/"annotation_error.json",dict(error=repr(error),traceback=traceback.format_exc(),fit_attempts=trace))
        raise


def tolerance_case(output, request, job):
    root=case_dir(output,job)
    label=annotation.read(root/"annotation_status.json")
    if not label["labeled"]:return dict(case_id=job["case_id"],success=False,reason="no_qualified_label")
    result=record_case(output,job,"tolerance",label["caps_rad"])
    if "episode" not in result:return result
    episode=Path(result["episode"])
    document=annotation.read(episode/"trajectory.json")
    aliases={str(f["subtask_index"]):0 for f in document["trajectory"]}
    caps=np.asarray(label["caps_rad"])[0]
    labels=[dict(subtask_index=int(i),pregrasp=caps[0].tolist(),postgrasp=caps[1].tolist()) for i in aliases]
    if not (episode/"tolerance_labels.json").exists():
        write_tolerance_labels(episode,labels,expected_trajectory_sha256=annotation.sha(episode/"trajectory.json"),
            source=dict(method="execute OOD nominal DSP16 ground truth through shared physical collector",
                label_policy=annotation.SEARCH_SOLUTION_LABEL_POLICY,nominal_annotation=str(root/"annotation_status.json"),
                observed_to_semantic_subtask=aliases,custom_layout_sha256=job["layout_sha256"]))
    load_rotation_tolerance(episode)
    return result


def run_parallel(function, output, request, jobs, workers, name):
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        futures={pool.submit(function,output,request,job):job for job in jobs}
        while futures:
            done,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                job=futures.pop(future)
                try:result=future.result()
                except Exception as error:result=dict(case_id=job["case_id"],error=repr(error))
                results.append(result)
                save(output/f"{name}_progress.json",dict(completed=len(results),total=len(jobs),results=results))
                print(json.dumps(dict(event=name,done=len(results),total=len(jobs),result=result)),flush=True)
    return results


def infer(output,request,jobs,port):
    import threading
    from tasktol.benchmark.openpi_services import ManagedOpenPIServices,OpenPIServiceConfig
    from tasktol.benchmark.offline_observation_runner import compare_recorded_actions
    from tasktol.policies.openpi.client import OpenPIWebsocketPolicy,OpenPIClientConfig
    pending=[]
    for job in jobs:
        for condition in ("nominal","tolerance"):
            p=case_dir(output,job)/f"{condition}_status.json"
            if not p.exists():continue
            status=annotation.read(p)
            if "episode" not in status:continue
            episode=Path(status["episode"])
            if not (episode/"tolerance_labels.json").exists():continue
            target=case_dir(output,job)/"inference"/condition
            if (target/"comparison.json").exists() and annotation.read(target/"inferences.json").get("complete"):
                continue
            pending.append((job,condition,episode,target))
    if not pending:return
    pool=ManagedOpenPIServices(OpenPIServiceConfig(gpu_ids=(0,),openpi_root=str(OPENPI),policy_config=MODEL,
        checkpoint=str(CHECKPOINT),asset_id=ASSET,port_base=port,local_port_base=port,memory_fraction=.72,
        request_timeout=300,startup_timeout=900),output/"services")
    stop=threading.Event()
    errors=[]
    def pulse():
        while not stop.wait(2):
            try:pool.pulse()
            except Exception as e:errors.append(repr(e));break
    policy=None;thread=None
    try:
        pool.start()
        thread=threading.Thread(target=pulse,daemon=True);thread.start()
        deadline=time.monotonic()+pool.config.startup_timeout
        while True:
            pool.check_alive()
            try:
                metadata=pool.probe(pool.endpoints[0])
                break
            except (OSError,TimeoutError):
                if time.monotonic()>deadline:raise TimeoutError("Local OpenPI startup timed out")
                time.sleep(1)
        # Client constructor performs the managed server handshake. It is
        # deliberately created only after data and labels have been closed.
        policy=OpenPIWebsocketPolicy(OpenPIClientConfig(port=port,connect_timeout=5,request_timeout=300,sampling_seed=42))
        assert policy.server_metadata["policy_config"]==MODEL
        save(output/"local_server_metadata.json",policy.server_metadata)
        for job,condition,episode,target in pending:
            policy.config=replace(policy.config,sampling_seed=annotation.stable_seed(20261116,job["task"],job["seed"],0))
            result=compare_recorded_actions(policy,episode,target,replan_steps=10)
            records=annotation.read(target/"inferences.json")["inferences"]
            assert all(np.asarray(r["response"]["rotation_tolerance"]).shape==(16,6) for r in records)
            assert not errors,errors
            print(json.dumps(dict(event="offline_inferred",case=job["case_id"],condition=condition,chunks=result["inference_count"])),flush=True)
    finally:
        stop.set()
        if thread:thread.join(timeout=5)
        if policy:policy.close()
        pool.close()


def summarize(output,request,jobs):
    analysis_path=ROOT/"analysis_results/joint13_tolerance_statistics_20261116/analyze.py"
    spec=importlib.util.spec_from_file_location("prior_tolerance_statistics",analysis_path)
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
    all_summary=[]
    for condition in ("nominal","tolerance"):
        for horizon in ("prefix10","full16"):
            rows=[];counts={};sources=[]
            for job in jobs:
                root=case_dir(output,job);inf=root/"inference"/condition/"inferences.json"
                if not inf.exists():continue
                recorded=annotation.read(inf)
                if not recorded.get("complete"):continue
                status=annotation.read(root/f"{condition}_status.json");episode=Path(status["episode"])
                document=annotation.read(episode/"trajectory.json");frames=document["trajectory"]
                truth=load_rotation_tolerance(episode)
                sources.append(dict(case=job["case_id"],condition=condition,source=str(episode),
                    success=status["success"],inferences=str(inf),inferences_sha256=annotation.sha(inf),
                    trajectory_sha256=annotation.sha(episode/"trajectory.json"),labels_sha256=annotation.sha(episode/"tolerance_labels.json")))
                counts[job["case_id"]]=len(recorded["inferences"])
                for block,rec in enumerate(recorded["inferences"]):
                    prediction=np.rad2deg(rec["response"]["rotation_tolerance"])
                    valid=min(rec["valid_truth_length"],10 if horizon=="prefix10" else 16)
                    for offset in range(valid):
                        i=rec["source_frame_index"]+offset;frame=frames[i]
                        target=np.rad2deg(truth[i]);pred=prediction[offset]
                        rows.append(dict(job_id=job["case_id"],task=job["task"],seed=job["seed"],frame=i,block=block,
                            subtask=0,phase=frame["phase"],variant="raw",prediction=pred,truth=target,error=pred-target))
            if not rows:continue
            blocks,stages=a.aggregate_groups(rows)
            total=[a.summarize(rows,blocks,stages,variant="raw",phase=phase) for phase in ["pre_post","pregrasp","postgrasp","grasp","release","all"]]
            per_task=[a.summarize(rows,blocks,stages,variant="raw",phase=phase,task=task) for task in TASKS for phase in ["pre_post","pregrasp","postgrasp"]]
            per_axis=[a.summarize(rows,blocks,stages,variant="raw",phase="pre_post",axis=i) for i in range(6)]
            entry=dict(condition=condition,horizon=horizon,episodes=len(counts),inference_chunks=sum(counts.values()),
                summary=total,per_task=per_task,per_axis=per_axis)
            all_summary.append(entry)
            tag=f"{condition}_{horizon}"
            a.write_csv(output/f"{tag}_blocks.csv",a.flatten(blocks,["prediction","truth","error","within_std"]))
            a.write_csv(output/f"{tag}_stages.csv",a.flatten(stages,["prediction","truth","error","between_std","frame_weighted_prediction"]))
            save(output/f"{tag}_sources.json",sources)
    result=dict(model=request["model"],checkpoint=request["checkpoint"],tasks=TASKS,
        protocol="video/state teacher-forced inference; expert nominal and ground-truth-tolerance recordings; model never controls physics",
        reference="OOD episode's own initial+16 DSP search labels, not in-distribution labels",error_sign="prediction minus label",
        units="degree",std_ddof=0,full16_overlap="full16 chunks overlap at cadence10; primary prefix10 avoids duplicate source frames",
        selected=sum(len(v) for v in annotation.read(output/"selection.json")["selected"].values()),results=all_summary)
    save(output/"summary.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["plan","collect","annotate","tolerance","infer","summarize","all"])
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--candidates",type=int,default=64)
    parser.add_argument("--port",type=int,default=8076)
    parser.add_argument("--limit",type=int,default=None)
    args=parser.parse_args();output=args.output.resolve()
    request=plan(output,args.candidates)
    if args.phase=="plan":return
    if args.phase in ["collect","all"]:
        selection=collect(output,request,args.workers)
        if args.phase=="collect":return
    else:selection=annotation.read(output/"selection.json")
    jobs=[j for task in TASKS for j in selection["selected"][task]]
    if args.limit is not None:jobs=jobs[:args.limit]
    if args.phase in ["annotate","all"]:run_parallel(annotate_case,output,request,jobs,args.workers,"annotation")
    if args.phase in ["tolerance","all"]:
        labeled=[j for j in jobs if (case_dir(output,j)/"annotation_status.json").exists()
                 and annotation.read(case_dir(output,j)/"annotation_status.json")["labeled"]]
        run_parallel(tolerance_case,output,request,labeled,args.workers,"tolerance")
    if args.phase in ["infer","all"]:infer(output,request,jobs,args.port)
    if args.phase in ["summarize","all"]:summarize(output,request,jobs)


if __name__=="__main__":main()

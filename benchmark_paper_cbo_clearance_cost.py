"""Paired recorder on/off timing through the same official grid backend."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_custom_layout_pre_grid import run_trial
from benchmark_paper_cbo_ablation import DEFAULT_OUTPUT, read_json


def one(job):
    root, data, point, repeat, record = job
    config = dict(data["grid_config"])
    case = f"{config['case']['task_id']}/{Path(config['root']).name}"
    config.update(root=str(Path(root)/"recorder_cost"/case/f"repeat_{repeat:02d}_{int(record)}"),
                  clearance_m=0.0, record_robot_table_clearance=record,
                  constraint_only_clearance_recording=False)
    config.pop("config_sha256",None)
    config["config_sha256"] = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    start=time.monotonic()
    row=run_trial(config,point["pre_caps_deg"])
    duration=time.monotonic()-start
    if not row["success"]:
        raise ValueError("Cost benchmark's originally successful point failed")
    payload=row["rollout"]
    return {"case":case,"repeat":repeat,"record":record,"wall_seconds":duration,
            "velocity":payload["standard_metrics"]["velocity_rad_s"],"frames":payload["frames"],
            "samples":payload["trajectory_metric_domains"]["optimized_10hz"]["samples"]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    manifest=read_json(args.output/"reference_manifest.json")
    chosen={}
    for filename in manifest["data"]:
        data=read_json(filename)
        config=data["grid_config"]
        task=config["case"]["task_id"]
        if Path(filename).parent.name.startswith("layout_") or task in chosen:
            continue
        good=sorted((o for o in data["points"] if o["success"]),key=lambda o:tuple(o["pre_caps_deg"]))
        if good:
            chosen[task]=data,good[0]
    jobs=[]
    for repeat in range(3):
        for task,(data,point) in sorted(chosen.items()):
            for record in (False,True) if repeat%2==0 else (True,False):
                jobs.append((str(args.output),data,point,repeat,record))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(one,jobs))
    pairs=[]
    for task,(data,point) in sorted(chosen.items()):
        case=f"{task}/{Path(data['grid_config']['root']).name}"
        for repeat in range(3):
            pair={r["record"]:r for r in records if r["case"]==case and r["repeat"]==repeat}
            off,on=pair[False],pair[True]
            if abs(off["velocity"]-on["velocity"])>1e-9 or off["frames"]!=on["frames"] or \
                    off["frames"]!=off["samples"] or on["frames"]!=on["samples"]:
                raise ValueError("Recorder altered the timing benchmark trajectory")
            pairs.append({"case":case,"repeat":repeat,"off_seconds":off["wall_seconds"],
                          "on_seconds":on["wall_seconds"],"ratio":on["wall_seconds"]/off["wall_seconds"]})
    result={"records":records,"pairs":pairs,"workers":args.workers,
            "median_pair_ratio":float(np.median([r["ratio"] for r in pairs])),
            "p95_pair_ratio":float(np.quantile([r["ratio"] for r in pairs],0.95)),
            "scope":"four task instances x three repeats; separate on/off simulation calls with same backend and trajectory"}
    write_json(args.output/"recorder_cost.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("records","pairs")},ensure_ascii=False))


if __name__=="__main__":
    main()

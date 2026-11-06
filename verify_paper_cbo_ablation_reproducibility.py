"""Verify real M1-M3 sequences in fresh processes and across saved checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo_ablation import DEFAULT_OUTPUT, VARIANTS, read_json, replay_one


def digest(path):
    state = read_json(path)["state"]
    return hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", "--output", dest="experiment", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--variant", choices=VARIANTS[1:], required=True)
    args = p.parse_args()
    manifest = read_json(args.experiment / f"manifest_{args.variant}.json")
    chosen = [f for f in manifest["data"] if any(s in f for s in (
        "/geometry_plate_ball/layout_01/", "/geometry_region_cylinder_upright/layout_03/",
        "/geometry_region_cylinder_lying/layout_01/"))]
    if len(chosen) != 3:
        raise ValueError("Expected three preregistered real audit cases")
    root = args.experiment / "reproducibility" / args.variant
    def job(filename,label,budget):
        return filename,str(root/label),args.variant,0,budget,manifest["settings"]
    for filename in chosen:
        replay_one(job(filename,"serial",12))
        replay_one(job(filename,"resumed",7))
    with ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(replay_one,[job(f,"parallel",12) for f in reversed(chosen)]))
        list(pool.map(replay_one,[job(f,"resumed",12) for f in chosen]))
    checks=[]
    for filename in chosen:
        p=Path(filename)
        case=Path(p.parent.parent.name)/p.parent.name
        hashes={label:digest(root/label/"search"/case/f"{args.variant}_000.json")
                for label in ("serial","parallel","resumed")}
        main=read_json(args.experiment/"search"/case/f"{args.variant}_000.json")["state"]["observations"]
        serial=read_json(root/"serial"/"search"/case/f"{args.variant}_000.json")["state"]["observations"]
        checks.append({"case":str(case),"state_hashes":hashes,"equal":len(set(hashes.values()))==1,
                       "main_prefix_matches":main[:len(serial)]==serial,"queries":len(serial)})
    result={"variant":args.variant,"checks":checks,
            "passed":all(c["equal"] and c["main_prefix_matches"] for c in checks)}
    write_json(root/"audit.json",result)
    if not result["passed"]:
        raise AssertionError("Ablation reproducibility audit failed")
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()

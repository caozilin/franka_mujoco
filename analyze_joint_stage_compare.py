"""Final velocities and secondary equal-actual-query prefix comparisons."""
from pathlib import Path
import statistics

from tasktol.data.annotation_io import write_json
from benchmark_joint_stage_compare import ARMS, OUTPUT
from benchmark_stage_joint_search import read, sha


def analyze(output=OUTPUT):
    summary=read(output/"summary.json")
    assert summary["complete"] and read(output/"verification.json")["complete"]
    results=summary["results"]
    rows=[]
    for name in sorted({r["case"] for r in results}):
        arms={}
        for arm in ARMS:
            selected=[r for r in results if r["case"]==name and r["arm"]==arm]
            values=[r["final_velocity_rad_s"] for r in selected if r["success"]]
            arms[arm]=dict(successes=len(values), repeats=len(selected),
                mean_velocity_rad_s=statistics.mean(values) if values else None,
                minimum_velocity_rad_s=min(values) if values else None,
                maximum_velocity_rad_s=max(values) if values else None,
                queries=[r["queries"] for r in selected],
                compute_seconds=[sum(b["compute_seconds"] for b in r["blocks"]) for r in selected])
        rows.append(dict(case=name,arms=arms))
    matched=[]
    threshold=summary["comparison_relative_threshold"]
    for joint in [r for r in results if r["arm"]=="joint"]:
        trace=read(joint["blocks"][0]["search_path"])["state"]["observations"]
        for arm in ("post_pre","pre_post"):
            seq=next(r for r in results if r["case"]==joint["case"] and r["repeat"]==joint["repeat"] and r["arm"]==arm)
            budget=min(len(trace),seq["queries"])
            feasible=[o for o in trace[:budget] if o["success"]]
            best=min(feasible,key=lambda o:(o["velocity_rad_s"],o["index"]),default=None)
            # Do not fabricate matching when joint exhausted earlier than sequential.
            if budget!=seq["queries"]:
                continue
            delta=(best["velocity_rad_s"]-seq["final_velocity_rad_s"])/seq["final_velocity_rad_s"] if best and seq["success"] else None
            matched.append(dict(case=joint["case"],repeat=joint["repeat"],comparator=arm,
                queries=budget,joint_prefix_success=best is not None,sequential_success=seq["success"],
                joint_prefix_velocity_rad_s=best["velocity_rad_s"] if best else None,
                sequential_velocity_rad_s=seq["final_velocity_rad_s"],relative_joint_minus_sequential=delta))
    counts={}
    for arm in ("post_pre","pre_post"):
        eligible=[p for p in matched if p["comparator"]==arm and p["relative_joint_minus_sequential"] is not None]
        counts[arm]=dict(paired_successes=len(eligible),
            joint_better=sum(p["relative_joint_minus_sequential"] < -threshold for p in eligible),
            joint_worse=sum(p["relative_joint_minus_sequential"] > threshold for p in eligible),
            within_threshold=sum(abs(p["relative_joint_minus_sequential"])<=threshold for p in eligible))
    payload=dict(cases=rows,equal_actual_query_pairs=matched,equal_actual_query_counts=counts,
        equal_actual_query_scope="secondary retrospective comparison of saved joint prefixes, not a new search policy",
        summary_sha256=sha(output/"summary.json"),verification_sha256=sha(output/"verification.json"),
        analysis_code_sha256=sha(__file__),comparison_relative_threshold=threshold,
        global_optimum_hit_rate=None)
    write_json(output/"analysis.json",payload)
    return payload


if __name__=="__main__":
    result=analyze()
    for row in result["cases"]:
        print(row)
    print(result["equal_actual_query_counts"])

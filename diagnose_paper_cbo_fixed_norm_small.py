"""One frozen-prefix kernel diagnostic for the small normalization experiment.

Post-hoc only: no new search, oracle evaluations, or algorithm changes.
"""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import load_author, pack, stable_seed, unpack
import benchmark_paper_cbo_clearance_only as experiment
from benchmark_paper_cbo_fixed_norm_small import OUTPUT
from diagnose_paper_cbo_clearance_only import candidate_summary


def probe(root, source, degradation):
    case, repeat = degradation["case"], degradation["repeat"]
    divergence = degradation["first_divergence"]
    prefix_n = divergence["query"] - 1
    original = unpack(experiment.read_json(root/"search"/case/f"a_{repeat:03d}.json")["state"])
    rows = sorted(experiment.read_json(source/"reference"/case/"grid_points.json")["points"],
                  key=lambda row: tuple(row["pre_caps_deg"]))
    search = experiment.ClearanceOnlySearch([r["pre_caps_deg"] for r in rows],
                stable_seed(20261008, case, repeat), retain=False,
                objective_normalization="initial_feasible", burnin=100, mcmc_iters=10)
    for o in original["observations"][:prefix_n]:
        index = search.ask()
        if index != o["index"]:
            raise AssertionError("Common prefix reproduction failed")
        search.tell_outcome(index, rows[index])
    candidates = [i for i in range(len(rows)) if i not in {o["index"] for o in search.state["observations"]}]
    search._acquisition(candidates)
    diagnostic = search.state["diagnostics"][-1]
    expected = next(d for d in original["diagnostics"] if d["after_queries"] == prefix_n)
    if experiment.state_digest(diagnostic) != experiment.state_digest(expected):
        raise AssertionError("Baseline prediction reproduction failed")
    GP, _, _, compute_ei = load_author(search.cache)
    anchor = search.state["objective_normalization"]
    mean, scale = anchor["offset_rad_s"], anchor["scale_rad_s"]
    target = (min(o["velocity_rad_s"] for o in search.state["observations"] if o["success"])-mean)/scale
    optimum = min(r["velocity_rad_s"] for r in rows if r["success"])
    predictions, variances = {}, []
    # Both fits condition on the SAME final A hyperparameter state, not on
    # independently reestimated kernels. This isolates the added observation.
    for arm, retain in (("a", False), ("b", True)):
        selected = experiment.objective_rows(search.state["observations"], retain)
        model = GP(search.x.shape[1], likelihood="noiseless", **search.options)
        values = np.array([o["observed_velocity_rad_s"] for o in selected])
        model.fit(search.x[[o["index"] for o in selected]], (values-mean)/scale,
                  hypers=deepcopy(search.state["objective_hypers"]), fit_hypers=False)
        mu, variance = model.predict(search.x[candidates])
        variances.append(variance*scale**2)
        ei = experiment.feasible_target_ei(model, search.x[candidates], target, compute_ei)*scale
        probabilities = np.array(diagnostic["probability_feasible"])
        predictions[arm] = candidate_summary(dict(candidate_indices=candidates,
            predicted_velocity_rad_s=(mu*scale+mean).tolist(),
            predicted_velocity_sd_rad_s=(np.sqrt(np.maximum(variance, 0))*scale).tolist(),
            probability_feasible=probabilities.tolist(), ei_rad_s=ei.tolist(),
            cei=(ei*probabilities).tolist()), rows, optimum)
    monotone = bool(np.all(variances[1] <= variances[0]+1e-12))
    if not monotone:
        raise AssertionError("Fixed-kernel conditional variance increased")
    return dict(case=case, repeat=repeat, common_queries=prefix_n,
        baseline_prefix_reproduced=True, normalization_anchor=anchor,
        added_observations=[{k:o[k] for k in ("pre_caps_deg", "observed_velocity_rad_s", "minimum_clearance_m")}
            for o in experiment.objective_rows(search.state["observations"], True) if not o["success"]],
        original_refit_predictions=divergence["candidate_summaries"],
        fixed_last_a_hyper_predictions=predictions, variance_monotone=monotone,
        maximum_variance_increase=float(np.max(variances[1]-variances[0])))


def main():
    result = experiment.read_json(OUTPUT/"analysis.json")
    probes = [probe(OUTPUT, experiment.SOURCE, d) for d in result["degraded_runs"]]
    output = dict(probes=probes, diagnostic_code_sha256=experiment.sha(__file__),
                  new_searches=0, new_simulations=0)
    write_json(OUTPUT/"fixed_kernel_diagnostics.json", pack(output))
    print(json.dumps(pack(output), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

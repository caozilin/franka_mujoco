"""Small paired CEI experiment: objective observations from clearance-only failures.

All evaluations replay the existing official-backend full-trajectory oracle.
The pinned author's GP, classifier, MCMC and CEI are used without source edits.
Independent checkpointed model RNG streams are an experimental pairing control.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.stats import norm, rankdata

from tasktol.data.annotation_io import write_json
from benchmark_paper_cbo import (
    SpearmintGridSearch, environment_manifest, load_author, pack, stable_seed, unpack,
)
from benchmark_paper_cbo_ablation import (
    feasible_target_ei, read_json, sha, validate_outcome,
)
from prepare_spearmint_reference import DEFAULT_CACHE

OUTPUT = Path("analysis_results/paper_cbo_clearance_only_fixed_norm_20261009")
SOURCE = Path("analysis_results/paper_cbo_small_20261008")
CASES = ("geometry_plate_ball/layout_01", "adjust_cylindrical_bottle/seed_036",
         "cylinder_to_narrow_box/seed_002")
ARMS = {"a": (False, False), "b": (True, False),
        "c": (False, True), "d": (True, True)}
OUTCOME_KEYS = ("trajectory_complete", "completion_provenance", "observed_velocity_rad_s",
                "clearance_pass", "other_pass", "minimum_clearance_m")
PROTOCOL = Path("experiment_records/2026-10-09_clearance_only/protocol_fixed_norm_zh.md")


def clearance_only(row):
    return (not row["success"] and row["trajectory_complete"] and
            row["clearance_pass"] is False and row["other_pass"] is True and
            row["observed_velocity_rad_s"] is not None and
            row["minimum_clearance_m"] is not None and
            0 < row["minimum_clearance_m"] < 0.005)


def objective_rows(observations, retain):
    return [o for o in observations if o["success"] or (retain and clearance_only(o))]


class ClearanceOnlySearch(SpearmintGridSearch):
    def __init__(self, caps, seed, *, retain=False, reburn=False,
                 objective_normalization="initial_feasible", **kwargs):
        super().__init__(caps, seed, objective_normalization=objective_normalization, **kwargs)
        self.retain, self.reburn = retain, reburn
        self.state.setdefault("model_rng", {
            k: np.random.RandomState(stable_seed(seed, "paired_model", k)).get_state()
            for k in ("constraint", "objective")})
        self.state.setdefault("diagnostics", [])

    def tell_outcome(self, index, row):
        validate_outcome(row["success"], row)
        super().tell(index, row["success"], row["velocity_rad_s"])
        self.state["observations"][-1].update({k: row[k] for k in OUTCOME_KEYS})

    def fit_model(self, name, model, indices, values):
        outside = np.random.get_state()
        np.random.set_state(self.state["model_rng"][name])
        try:
            key = name + "_hypers"
            self.state[key] = model.fit(self.x[indices], values,
                                       hypers=self.state[key], reburn=self.reburn)
            self.state["model_rng"][name] = np.random.get_state()
        finally:
            np.random.set_state(outside)

    def selected_objective_rows(self, observations):
        return objective_rows(observations, self.retain)

    def _acquisition(self, candidates):
        GP, GPClassifier, average, compute_ei = load_author(self.cache)
        obs, pred = self.state["observations"], self.x[candidates]
        constraint = GPClassifier(self.x.shape[1], likelihood="step", **self.options)
        self.fit_model("constraint", constraint, [o["index"] for o in obs],
                       np.array([float(o["success"]) for o in obs]))
        probabilities = constraint.function_over_hypers(constraint.pi, pred, compute_grad=False)
        feasible = [o for o in obs if o["success"]]
        selected = self.selected_objective_rows(obs)
        diagnostic = {"after_queries": len(obs), "candidate_indices": candidates,
                      "probability_feasible": probabilities.tolist(),
                      "objective_indices": [o["index"] for o in selected],
                      "added_clearance_indices": [o["index"] for o in selected if not o["success"]]}
        if not feasible:
            diagnostic["cei"] = probabilities.tolist()
            self.state["diagnostics"].append(diagnostic)
            return probabilities, probabilities
        values = np.array([o["observed_velocity_rad_s"] for o in selected])
        mean, scale = self.objective_standardization(values)
        target = (min(o["velocity_rad_s"] for o in feasible) - mean) / scale
        objective = GP(self.x.shape[1], likelihood="noiseless", **self.options)
        self.fit_model("objective", objective, [o["index"] for o in selected], (values - mean) / scale)
        ei = objective.function_over_hypers(
            lambda: feasible_target_ei(objective, pred, target, compute_ei))
        scores = average([objective, constraint], lambda:
                         feasible_target_ei(objective, pred, target, compute_ei) *
                         constraint.pi(pred, compute_grad=False))
        mu, second = objective.function_over_hypers(
            lambda: (objective.predict(pred)[0],
                     objective.predict(pred)[1] + objective.predict(pred)[0] ** 2))
        diagnostic.update(cei=scores.tolist(), ei_rad_s=(ei * scale).tolist(),
                          predicted_velocity_rad_s=(mu * scale + mean).tolist(),
                          predicted_velocity_sd_rad_s=(np.sqrt(np.maximum(second - mu**2, 0))*scale).tolist(),
                          standardization_mean=mean, standardization_scale=scale)
        self.state["diagnostics"].append(diagnostic)
        return scores, probabilities


def state_digest(state):
    return hashlib.sha256(json.dumps(pack(state), sort_keys=True).encode()).hexdigest()


def run_one(job):
    root, source, case, arm, repeat, budget, code_sha = job
    root, source = Path(root), Path(source)
    path = source / "reference" / case / "grid_points.json"
    data = read_json(path)
    rows = sorted(data["points"], key=lambda o: tuple(o["pre_caps_deg"]))
    if {tuple(o["pre_caps_deg"]) for o in rows} != set(product(*data["grid_config"]["levels_deg"])):
        raise ValueError("Incomplete reference grid")
    retain, strong = ARMS[arm]
    config = dict(case=case, arm=arm, repeat=repeat, reference_sha256=sha(path),
                  code_sha256=code_sha, protocol_sha256=sha(PROTOCOL),
                  normalization_policy="initial_feasible", normalization_code_sha256=sha("benchmark_paper_cbo.py"),
                  burnin=200 if strong else 100, mcmc_iters=100 if strong else 10,
                  reburn=strong, retain_clearance_only=retain, independent_model_rng=True)
    fingerprint = state_digest(config)
    checkpoint = root / "search" / case / f"{arm}_{repeat:03d}.json"
    state, elapsed = None, 0.
    if checkpoint.exists():
        saved = read_json(checkpoint)
        if saved["config_sha256"] != fingerprint:
            raise ValueError("Changed experiment checkpoint configuration")
        state, elapsed = unpack(saved["state"]), saved["compute_seconds"]
    seed = stable_seed(20261008, case, repeat)
    search = ClearanceOnlySearch([o["pre_caps_deg"] for o in rows], seed, retain=retain,
                                reburn=strong, burnin=config["burnin"],
                                mcmc_iters=config["mcmc_iters"], state=state)
    while len(search.state["observations"]) < budget:
        start = time.monotonic()
        i = search.ask()
        search.tell_outcome(i, rows[i])
        elapsed += time.monotonic() - start
        write_json(checkpoint, dict(config=config, config_sha256=fingerprint,
                                   compute_seconds=elapsed, state=pack(search.state)))
    return dict(case=case, arm=arm, repeat=repeat, queries=budget, compute_seconds=elapsed)


def rank_rhat(chains):
    """Rank-normalized split/folded Rhat (Vehtari et al., 2021)."""
    a = np.asarray(chains, dtype=float)
    half = a.shape[1] // 2
    if a.shape[0] < 2 or half < 2:
        return None
    split = np.concatenate([a[:, :half], a[:, -half:]], axis=0)
    def compute(x):
        ranks = rankdata(x.ravel(), method="average")
        z = norm.ppf((ranks - 0.375) / (len(ranks) + 0.25)).reshape(x.shape)
        w = np.mean(np.var(z, axis=1, ddof=1))
        if w < 1e-30:
            return None
        b = z.shape[1] * np.var(z.mean(axis=1), ddof=1)
        return float(np.sqrt(((z.shape[1]-1)/z.shape[1]*w + b/z.shape[1])/w))
    results = [compute(split), compute(np.abs(split - np.median(split)))]
    return max(r for r in results if r is not None) if any(r is not None for r in results) else None


def classifier_diagnostic(job):
    root, source, strong, chain_seed = job
    source = Path(source)
    case = "cylinder_to_narrow_box/seed_002"
    rows = sorted(read_json(source / "reference" / case / "grid_points.json")["points"],
                  key=lambda o: tuple(o["pre_caps_deg"]))
    old = unpack(read_json(source / "search" / case / "m1_002.json")["state"])
    observations = old["observations"][:15]
    search = SpearmintGridSearch([r["pre_caps_deg"] for r in rows], 0)
    _, GPClassifier, _, _ = load_author(DEFAULT_CACHE)
    outside = np.random.get_state()
    np.random.seed(chain_seed)
    start = time.monotonic()
    try:
        model = GPClassifier(search.x.shape[1], likelihood="step",
                             burnin=200 if strong else 100, mcmc_iters=100 if strong else 10)
        model.fit(search.x[[o["index"] for o in observations]],
                  np.array([float(o["success"]) for o in observations]),
                  hypers=deepcopy(old["ablation_hypers"]["success"]), reburn=strong)
        probability = model.function_over_hypers(model.pi, search.x, compute_grad=False)
        traces = {}
        for name in model._hypers_list[0]:
            a = np.array([h[name] for h in model._hypers_list]).reshape(model.num_states, -1)
            for j in range(a.shape[1]):
                traces[f"{name}_{j}"] = a[:, j].tolist()
        seen = {o["index"] for o in observations}
        holdout = [i for i in range(len(rows)) if i not in seen]
        optimum = min(r["velocity_rad_s"] for r in rows if r["success"])
        best = next(i for i, r in enumerate(rows) if r["success"] and r["velocity_rad_s"] == optimum)
        result = dict(strong=strong, seed=chain_seed, observations=15,
                      probability=probability.tolist(), traces=traces,
                      holdout_brier=float(np.mean([(probability[i]-rows[i]["success"])**2 for i in holdout])),
                      optimum_probability=float(probability[best]), optimum_index=best,
                      falsely_excluded_feasible=int(sum(rows[i]["success"] and probability[i] < 1e-6 for i in holdout)),
                      compute_seconds=time.monotonic()-start)
    finally:
        np.random.set_state(outside)
    write_json(Path(root) / "fixed_labels" / f"{'strong' if strong else 'old'}_{chain_seed}.json", result)
    return {k: v for k, v in result.items() if k not in ("traces", "probability")}


def score(obs, optimum):
    first = next((i+1 for i, o in enumerate(obs) if o["success"] and
                  o["velocity_rad_s"] <= optimum*1.01 + 1e-12), 17)
    exact = next((i+1 for i, o in enumerate(obs) if o["success"] and
                  o["velocity_rad_s"] <= optimum + 1e-12), 17)
    best = min((o["velocity_rad_s"] for o in obs if o["success"]), default=None)
    return dict(first_1pct_or_17=first, first_exact_or_17=exact,
                near8=first <= 8, near16=first <= 16, exact16=exact <= 16,
                best_velocity_rad_s=best,
                regret_pct=100*(best/optimum-1) if best is not None else None,
                added_objectives=sum(clearance_only(o) for o in obs))


def analyze(root, source):
    cases, degraded = [], []
    normalization_policies = set()
    for case in CASES:
        rows = sorted(read_json(source / "reference" / case / "grid_points.json")["points"],
                      key=lambda o: tuple(o["pre_caps_deg"]))
        optimum = min(o["velocity_rad_s"] for o in rows if o["success"])
        item = dict(case=case, optimum_velocity_rad_s=optimum,
                    clearance_only_points=sum(clearance_only(r) for r in rows), runs={})
        states = {}
        for arm in ARMS:
            item["runs"][arm] = []
            for repeat in range(3):
                saved = read_json(root / "search" / case / f"{arm}_{repeat:03d}.json")
                state = unpack(saved["state"])
                anchor = state.get("objective_normalization")
                normalization_policies.add(anchor["policy"] if anchor is not None else "legacy_dynamic")
                states[arm, repeat] = state
                obs = state["observations"]
                if len(obs) != 16 or len({o["index"] for o in obs}) != 16:
                    raise AssertionError("Budget or uniqueness violation")
                for o in obs:
                    if any(o[k] != rows[o["index"]][k] for k in OUTCOME_KEYS + ("success", "velocity_rad_s")):
                        raise AssertionError("Oracle disagreement")
                s = score(obs, optimum)
                s["added_objectives"] = s["added_objectives"] if ARMS[arm][0] else 0
                item["runs"][arm].append(dict(repeat=repeat, compute_seconds=saved["compute_seconds"], **s))
                for diag in state["diagnostics"]:
                    if anchor is not None and "standardization_mean" in diag and (
                        diag["standardization_mean"] != anchor["offset_rad_s"] or
                        diag["standardization_scale"] != anchor["scale_rad_s"]):
                        raise AssertionError("Objective normalization drifted during search")
                    if any(not rows[i]["success"] and not clearance_only(rows[i]) for i in diag["objective_indices"]):
                        raise AssertionError("Non-clearance failure leaked into objective GP")
        for repeat in range(3):
            initials = [[o["index"] for o in states[a, repeat]["observations"][:4]] for a in ARMS]
            if any(i != initials[0] for i in initials):
                raise AssertionError("Unpaired initial design")
            anchors = [states[a,repeat].get("objective_normalization") for a in ARMS]
            if any(a != anchors[0] for a in anchors):
                raise AssertionError("Unpaired objective normalization anchors")
            for base, added in (("a", "b"), ("c", "d")):
                old, new = states[base, repeat], states[added, repeat]
                a, b = item["runs"][base][repeat], item["runs"][added][repeat]
                divergence = next((i for i, (u,v) in enumerate(zip(old["observations"], new["observations"]))
                                   if u["index"] != v["index"]), None)
                if divergence is not None:
                    ds = [next(d for d in st["diagnostics"] if d["after_queries"] == divergence)
                          for st in (old, new)]
                    if ds[0]["probability_feasible"] != ds[1]["probability_feasible"]:
                        raise AssertionError("Constraint RNG coupling at first divergence")
                if b["first_1pct_or_17"] > a["first_1pct_or_17"] or b["regret_pct"] > a["regret_pct"] + 1e-9:
                    optimum_indices = [i for i,r in enumerate(rows) if r["success"] and r["velocity_rad_s"] <= optimum*1.01+1e-12]
                    last = new["diagnostics"][-1]
                    candidates = last["candidate_indices"]
                    probe = [{"caps": rows[i]["pre_caps_deg"], "index": i,
                              "p_feasible": last["probability_feasible"][candidates.index(i)],
                              "cei": last["cei"][candidates.index(i)],
                              "ei_rad_s": last["ei_rad_s"][candidates.index(i)],
                              "predicted_velocity": last["predicted_velocity_rad_s"][candidates.index(i)]}
                             for i in optimum_indices if i in candidates]
                    degraded.append(dict(case=case, repeat=repeat, comparison=f"{added}-{base}",
                        base_score=a, added_score=b, divergence_query=divergence+1 if divergence is not None else None,
                        last_unqueried_near_optimal=probe,
                        trace=[dict(query=j+1, **o) for j,o in enumerate(new["observations"])]))
        cases.append(item)
    summaries = {}
    for arm in ARMS:
        runs = [r for c in cases for r in c["runs"][arm]]
        summaries[arm] = {k: float(np.mean([r[k] for r in runs])) for k in
                          ("near8", "near16", "exact16", "first_1pct_or_17", "first_exact_or_17", "regret_pct")}
        summaries[arm]["compute_median_seconds"] = float(np.median([r["compute_seconds"] for r in runs]))
        summaries[arm]["added_objectives"] = sum(r["added_objectives"] for r in runs)
    diagnostics = {}
    for mode in ("old", "strong"):
        chains = [read_json(root / "fixed_labels" / f"{mode}_{s}.json") for s in (321, 654, 987)]
        rhats = {k: rank_rhat([c["traces"][k] for c in chains]) for k in chains[0]["traces"]}
        diagnostics[mode] = dict(
            chains=[{k:v for k,v in c.items() if k not in ("traces", "probability")} for c in chains],
            rank_split_folded_rhat=rhats,
            maximum_rhat=max(v for v in rhats.values() if v is not None),
            mean_holdout_brier=float(np.mean([c["holdout_brier"] for c in chains])))
    if len(normalization_policies) != 1:
        raise AssertionError("Mixed normalization policies in one experiment")
    result = dict(cases=cases, summaries=summaries, degraded=degraded, fixed_labels=diagnostics,
                  objective_normalization_policy=next(iter(normalization_policies)),
                  audit=dict(initials_paired=True, only_clearance_failure_objectives=True,
                             constraint_predictions_equal_before_first_divergence=True,
                             oracle_equal=True, no_repeated_queries=True),
                  new_simulations=0, searches=36, cached_queries=576)
    write_json(root / "analysis.json", result)
    return result


def render(result):
    policy = result.get("objective_normalization_policy", "legacy_dynamic")
    normalization_text = ("四组初始合格速度的归一化基准全程冻结。" if policy=="initial_feasible" else
                          "四组使用事先指定的固定速度归一化基准。" if policy=="fixed" else
                          "历史实验使用随目标训练样本变化的动态归一化，未应用后续修复。")
    lines = ["# 仅桌面净空失败速度观测：小规模配对实验", "",
             "3实例×3固定重复×4方法，4初始点，16查询上限。36搜索、576缓存查询，新增物理模拟0。",
             "A/B：burn100、10状态、延续热启动；C/D：每轮reburn200、100状态。",
             "B/D仅加入完整、其他验收通过、最小净空0–5mm的失败速度；不加入放置失败/求解失败/接触轨迹。",
             "四组均使用独立目标/分类随机流；" + normalization_text,
             "A为同模型的配对对照，不等同于旧单随机流M0的具体序列。",
             "沿用作者Matérn52、BetaWarp、硬符号GP分类、CEI；可行最优值才作incumbent。",
             "", "| 组 | 8次内≤1% | 16次内≤1% | 16次精确最优 | 首次≤1%均值(未达记17) | 额外速度数 | 模型中位秒 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, s in result["summaries"].items():
        lines.append(f"| {arm.upper()} | {100*s['near8']:.1f}% | {100*s['near16']:.1f}% | "
                     f"{100*s['exact16']:.1f}% | {s['first_1pct_or_17']:.2f} | {s['added_objectives']} | "
                     f"{s['compute_median_seconds']:.2f} |")
    lines += ["", "## 逐实例首次≤1%查询数", "", "| 实例 | A(3重复) | B | C | D |", "|---|---|---|---|---|"]
    for c in result["cases"]:
        vals = [", ".join(str(r["first_1pct_or_17"]) for r in c["runs"][a]) for a in ARMS]
        lines.append("| " + c["case"] + " | " + " | ".join(vals) + " |")
    lines += ["", "## 固定15标签的分类推断诊断", "",
              "使用此前窄盒seed2第3重复的相同15标签，三个固定随机种子，从相同暖状态启动。",
              "留出Brier只用于诊断，不提供给搜索器；Rhat取rank-normalized split/folded最大值。",
              "| 推断 | 真最优p(3链) | 平均留出Brier | 最大Rhat |", "|---|---|---:|---:|"]
    for mode, d in result["fixed_labels"].items():
        lines.append(f"| {mode} | " + ", ".join(f"{c['optimum_probability']:.6g}" for c in d["chains"]) +
                     f" | {d['mean_holdout_brier']:.4f} | {d['maximum_rhat']:.3f} |")
    lines += ["", "Rhat>1.01表明此小预算没有建立跨链收敛证据。加采样预算本身不保证修复。",
              "", "## 退化逐步证据", ""]
    for d in result["degraded"]:
        lines += [f"### {d['case']} / repeat{d['repeat']} / {d['comparison']}", "",
                  f"首次路径分叉：第{d['divergence_query']}次。≤1%查询数 "
                  f"{d['base_score']['first_1pct_or_17']}→{d['added_score']['first_1pct_or_17']}；"
                  f"16次regret {d['base_score']['regret_pct']:.3f}%→{d['added_score']['regret_pct']:.3f}%。",
                  "", "最后一轮仍未查询的≤1%点：`"+json.dumps(d["last_unqueried_near_optimal"], ensure_ascii=False)+"`。",
                  "", "| 次数 | 6维PRE容差 | 成功 | 仅净空失败 | 原始完整速度 | 最小净空mm |", "|---|---|---|---|---:|---:|"]
        for o in d["trace"]:
            v = o["observed_velocity_rad_s"]
            c = o["minimum_clearance_m"]
            lines.append(f"| {o['query']} | {o['pre_caps_deg']} | {o['success']} | {clearance_only(o)} | "
                         f"{v if v is not None else '—'} | {c*1000 if c is not None else '—'} |")
    lines += ["", "## 初步判据", "",
              "同推断预算配对比较B−A、D−C：首次≤1%均值至少减少20%，16次命中率不降，至少2/3实例改善，才建议扩大验证。",
              "若未达此门槛，不默认开启。9配对/预算为机制初筛，不能据此作总体显著性结论。",
              "完整网格仅用于评分和事后诊断，search只接收已查询观测；所有检查点包含随机流和热启动状态。",
              "", "方法：[Gelbart et al., UAI 2014](https://arxiv.org/abs/1403.5607)。",
              "收敛诊断：[Vehtari et al., Bayesian Analysis 2021](https://arxiv.org/abs/1903.08008)。"]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        if os.environ.get(key) != "1":
            p.error(f"Set {key}=1 before Python")
    if args.audit:
        case, arm, repeat = CASES[2], "b", 2
        audit_root = args.output/"reproducibility"/sha(__file__)[:12]
        def job(label, budget):
            return (str(audit_root/label), str(args.source), case, arm, repeat, budget, sha(__file__))
        run_one(job("fresh", 8))
        run_one(job("resumed", 6))
        with ProcessPoolExecutor(max_workers=1) as pool:
            pool.submit(run_one, job("resumed", 8)).result()
        states = [read_json(audit_root/label/"search"/case/f"{arm}_{repeat:03d}.json")["state"]
                  for label in ("fresh", "resumed")]
        main_state = read_json(args.output/"search"/case/f"{arm}_{repeat:03d}.json")["state"]
        result = dict(exact_states_equal=states[0]==states[1],
                      main_prefix_equal=states[0]["observations"]==main_state["observations"][:8])
        write_json(args.output/"reproducibility"/"audit.json", result)
        write_json(audit_root/"audit.json", {**result, "audit_source_sha256": sha(__file__)})
        if not all(result.values()):
            raise AssertionError("Reproducibility audit failed")
        print(json.dumps(result), flush=True)
        return
    manifest = dict(cases=CASES, arms=ARMS, replicates=3, budget=16, initial_points=4,
                    normalization_policy="initial_feasible", normalization_code_sha256=sha("benchmark_paper_cbo.py"),
                    workers=args.workers, code_sha256=sha(__file__), protocol_sha256=sha(PROTOCOL),
                    references={c: sha(args.source/"reference"/c/"grid_points.json") for c in CASES},
                    environment=environment_manifest(DEFAULT_CACHE), new_simulations=0)
    target = args.output/"manifest.json"
    if target.exists() and read_json(target) != json.loads(json.dumps(manifest)):
        raise ValueError("Changed experiment manifest")
    write_json(target, manifest)
    diagnostics = [(str(args.output), str(args.source), strong, seed)
                   for strong in (False, True) for seed in (321, 654, 987)]
    jobs = [(str(args.output), str(args.source), c, a, r, 16, sha(__file__))
            for a in ARMS for c in CASES for r in range(3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(classifier_diagnostic, j) for j in diagnostics]
        futures += [pool.submit(run_one, j) for j in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            progress = dict(completed=n, total=len(futures), result=future.result())
            write_json(args.output/"progress.json", progress)
            print(json.dumps(progress), flush=True)
    result = analyze(args.output, args.source)
    (args.output/"report_zh.md").write_text(render(result))
    write_json(args.output/"completion.json", dict(complete=True, searches=36, cached_queries=576,
                                                 fixed_data_fits=6, new_simulations=0))
    print(json.dumps(result["summaries"]), flush=True)


if __name__ == "__main__":
    main()

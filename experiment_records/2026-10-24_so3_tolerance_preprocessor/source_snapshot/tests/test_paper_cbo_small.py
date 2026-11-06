from benchmark_paper_cbo_small import CASES, LABELS, exploratory_decision


def test_small_cohort_and_frozen_exploratory_gates():
    assert len(CASES)==len(LABELS)==6 and len(set(CASES))==6
    assert exploratory_decision(0.12,1.0,0,0,3,1.5).startswith("值得保留")
    assert exploratory_decision(0,0.75,0,0,3,1.5).startswith("值得保留")
    assert exploratory_decision(0.05,0.95,0,0,3,1.5).startswith("暂不添加")
    assert exploratory_decision(0.20,0.75,0,0,2,1.5).startswith("暂不添加")
    assert exploratory_decision(0.20,0.75,-0.01,0,4,1.5).startswith("不建议添加")
    assert exploratory_decision(0.20,0.75,0,-0.01,4,1.5).startswith("不建议添加")
    assert exploratory_decision(0.20,0.75,0,0,4,2.1).startswith("质量有收益")

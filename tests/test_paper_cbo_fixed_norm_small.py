import pytest

from benchmark_paper_cbo_fixed_norm_small import paired_comparison, summarize


def run(exact,near=None):
    near = exact if near is None else near
    return dict(first_exact_or_17=exact,first_1pct_or_17=near,near8=near<=8,
                near16=near<=16,exact16=exact<=16,compute_seconds=1.)


def test_paired_metrics_and_censored_failures():
    a,b = [run(10),run(17),run(3)],[run(8),run(17),run(4)]
    result = paired_comparison(a,b)
    assert (result["improved"],result["degraded"],result["tied"])==(1,1,1)
    assert result["exact_query_ratio"]==pytest.approx(29/30)
    assert result["exact16_difference"]==0
    assert summarize(a)["exact16"]==pytest.approx(2/3)
    with pytest.raises(ValueError):
        paired_comparison(a,b[:1])

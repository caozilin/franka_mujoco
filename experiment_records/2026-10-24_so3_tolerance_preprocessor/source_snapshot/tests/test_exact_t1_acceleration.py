from copy import deepcopy

import numpy as np
import pytest

from benchmark_paper_cbo import pack, unpack
from continuous_t1_search import CONTINUOUS_CACHE, load_gradient_author
from exact_t1_acceleration import BetaWarpCache, MemoizedT1Search, memoized_beta_warps
from tests.test_continuous_t1_search import INITIAL, MAXIMUM, observe, run, search

pytestmark = pytest.mark.skipif(not (CONTINUOUS_CACHE/'provenance.json').exists(), reason='Author reference unavailable')


def test_cached_warp_keeps_exact_forward_and_backward_state_and_restores_method():
    load_gradient_author(CONTINUOUS_CACHE)
    from spearmint.transformations.beta_warp import BetaWarp
    original = BetaWarp.forward_pass
    w = BetaWarp(2)
    w.alpha.value = np.array([.4, 2.3])
    w.beta.value = np.array([1.4, .7])
    x = np.array([[0., 1.], [.3, .7], [1., 0.]])
    v = np.arange(6.).reshape(3, 2)
    forward, grad = w.forward_pass(x), w.backward_pass(v)
    with memoized_beta_warps() as store:
        np.testing.assert_array_equal(w.forward_pass(x), forward)
        w.forward_pass(1-x)  # A different forward must not contaminate cache-hit VJP.
        np.testing.assert_array_equal(w.forward_pass(x), forward)
        np.testing.assert_array_equal(w.backward_pass(v), grad)
        assert store.hits == 1 and store.misses == 2
        changed = w.forward_pass(x)
        changed[:] = -5  # Returned arrays must not alias stored values.
        np.testing.assert_array_equal(w.forward_pass(x), forward)
        w.alpha.value[0] = 2.
        actual = w.forward_pass(x)
        np.testing.assert_array_equal(actual, original(w, x))
    assert BetaWarp.forward_pass is original


def test_cache_limits_invalid_bounds_and_exception_restoration():
    load_gradient_author(CONTINUOUS_CACHE)
    from spearmint.transformations.beta_warp import BetaWarp
    original = BetaWarp.forward_pass
    w = BetaWarp(1)
    with pytest.raises(RuntimeError, match='sentinel'):
        with memoized_beta_warps(max_entries=2, max_bytes=256) as store:
            for x in (.1, .2, .3, .4):
                w.forward_pass(np.array([[x]]))
            assert len(store.entries) == 2 and store.nbytes <= 256 and store.evictions == 2
            with pytest.warns(UserWarning, match='negative'):
                w.forward_pass(np.array([[-.1]]))
            assert store.skipped == 1
            with memoized_beta_warps() as nested:
                assert nested is store
            raise RuntimeError('sentinel')
    assert BetaWarp.forward_pass is original


def test_public_beta_ufunc_matches_original_at_edges_extreme_and_random_hypers():
    load_gradient_author(CONTINUOUS_CACHE)
    from spearmint.transformations.beta_warp import BetaWarp
    original = BetaWarp.forward_pass
    rng = np.random.default_rng(149)
    w = BetaWarp(8)
    x = np.vstack((np.zeros((1, 8)), -np.zeros((1, 8)), np.ones((1, 8)),
        np.full((1, 8), np.nextafter(0., 1.)),
        np.full((1, 8), np.nextafter(1., 0.)), rng.random((40, 8))))
    for _ in range(30):
        w.alpha.value = np.exp(rng.uniform(np.log(.1), np.log(10), 8))
        w.beta.value = np.exp(rng.uniform(np.log(.1), np.log(10), 8))
        expected = original(w, x)
        try:
            expected_grad = w.backward_pass(np.ones_like(x))
        except OverflowError:
            expected_grad = None  # Preserve the original PDF's subnormal failure.
        with memoized_beta_warps():
            actual = w.forward_pass(x)
            assert actual.tobytes() == expected.tobytes()
            if expected_grad is None:
                with pytest.raises(OverflowError):
                    w.backward_pass(np.ones_like(x))
            else:
                assert w.backward_pass(np.ones_like(x)).tobytes() == expected_grad.tobytes()


def test_entire_original_sampling_state_and_gradients_are_bit_identical():
    before = pack(np.random.get_state())
    normal = run(search(), 6)
    fast = MemoizedT1Search(MAXIMUM, 123, initial_caps=INITIAL,
        burnin=2, mcmc_iters=2, sobol_points=32, restarts=2, optimizer_maxiter=20)
    run(fast, 6)
    assert pack(fast.state) == pack(normal.state)
    assert fast.last_cache_statistics['hits'] > 0
    resumed = MemoizedT1Search(MAXIMUM, 123, initial_caps=INITIAL,
        state=unpack(pack(deepcopy(fast.state))), burnin=2, mcmc_iters=2,
        sobol_points=32, restarts=2, optimizer_maxiter=20)
    assert resumed.ask() == normal.ask()
    assert pack(resumed.state) == pack(normal.state)
    assert pack(np.random.get_state()) == before


def test_fixed_posterior_acquisition_values_and_gradients_are_byte_identical():
    normal = run(search(), 4)
    evaluate, _ = normal.fit_acquisition()
    points = [np.array([.17, .73]), np.array([0., 1.]), np.array([.9, .03])]
    expected = [evaluate(x, True) for x in points]
    with memoized_beta_warps() as store:
        for x, (value, gradient) in zip(points, expected):
            v, g = evaluate(x, True)
            assert np.asarray(v).tobytes() == np.asarray(value).tobytes()
            assert np.asarray(g).tobytes() == np.asarray(gradient).tobytes()
        assert store.hits > 0


def test_invalid_capacity_rejected():
    with pytest.raises(ValueError, match='Positive'):
        BetaWarpCache(0)

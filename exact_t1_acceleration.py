"""Bounded, bit-preserving memoization for existing author T1 Beta warps.

This module instruments the installed research-only Spearmint at runtime; it
does not redistribute, modify, or replace its inference/optimizer code. For
valid float64 unit-box inputs it uses the public scipy.special.betainc ufunc
underlying scipy.stats.beta.cdf. Other inputs call the original method. Cache
hits preserve its saved backward-pass input.
All author licensing/provenance remains in the existing reference installation.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from unittest.mock import patch

import numpy as np
from scipy.special import betainc

from continuous_t1_search import (CONTINUOUS_CACHE, ContinuousPrePostT1Search,
    ContinuousT1Search, load_gradient_author)

_ACTIVE = ContextVar('tasktol_exact_beta_cache', default=None)
_LOCK = RLock()


class BetaWarpCache:
    def __init__(self, max_entries=4096, max_bytes=32*1024*1024):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError('Positive cache limits required')
        self.max_entries, self.max_bytes = int(max_entries), int(max_bytes)
        self.entries = OrderedDict()
        self.nbytes = self.hits = self.misses = self.skipped = self.evictions = 0

    @staticmethod
    def array_key(x):
        return x.dtype.str, x.shape, x.tobytes(order='C')

    def forward(self, original, warp, inputs):
        x = np.asarray(inputs)
        alpha, beta = np.asarray(warp.alpha.value), np.asarray(warp.beta.value)
        key = (warp, self.array_key(alpha), self.array_key(beta), self.array_key(x))
        if key in self.entries:
            self.hits += 1
            result, _ = self.entries[key]
            self.entries.move_to_end(key)
            warp._inputs = x.copy()
            return result.copy()
        # Preserve original warnings, truncation, invalid-value and shape/error
        # handling. Check only on misses: valid entries are keyed by ALL input
        # and parameter bytes, so validation on hits would be redundant cost.
        if (any(a.dtype != np.float64 for a in (x, alpha, beta))
                or not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
                or not np.isfinite(alpha).all() or not np.isfinite(beta).all()
                or np.any(alpha <= 0) or np.any(beta <= 0)):
            self.skipped += 1
            return original(warp, inputs)
        # The object itself in the key prevents id-reuse collisions. Parameter
        # bytes invalidate the entry even for in-place MCMC parameter updates.
        self.misses += 1
        # The original forward stores a copy before evaluating the CDF. On the
        # validated domain, stats.beta.cdf delegates to this same public ufunc.
        # Retain the original backward/PDF, including its boundary policy.
        warp._inputs = x.copy()
        result = betainc(alpha, beta, warp._inputs)
        size = x.nbytes+alpha.nbytes+beta.nbytes+result.nbytes
        if size <= self.max_bytes:
            while self.entries and (len(self.entries) >= self.max_entries or self.nbytes+size > self.max_bytes):
                _, (_, removed_bytes) = self.entries.popitem(last=False)
                self.nbytes -= removed_bytes
                self.evictions += 1
            self.entries[key] = (result.copy(), size)
            self.nbytes += size
        return result

    def statistics(self):
        return dict(hits=self.hits, misses=self.misses, skipped=self.skipped,
            evictions=self.evictions, entries=len(self.entries), bytes=self.nbytes,
            max_entries=self.max_entries, max_bytes=self.max_bytes)


@contextmanager
def memoized_beta_warps(cache=CONTINUOUS_CACHE, *, max_entries=4096, max_bytes=32*1024*1024):
    """Process-local instrumentation; restore methods even on exceptions.

    Other threads bypass the cache through ContextVar. Concurrent accelerated
    calls serialize patch lifetime. Nested contexts reuse their outer cache.
    """
    if _ACTIVE.get() is not None:
        yield _ACTIVE.get()
        return
    load_gradient_author(cache)
    from spearmint.transformations.beta_warp import BetaWarp
    with _LOCK:
        original = BetaWarp.forward_pass
        store = BetaWarpCache(max_entries, max_bytes)
        def forward(warp, inputs):
            active = _ACTIVE.get()
            return original(warp, inputs) if active is None else active.forward(original, warp, inputs)
        token = _ACTIVE.set(store)
        try:
            with patch.object(BetaWarp, 'forward_pass', forward):
                yield store
        finally:
            _ACTIVE.reset(token)


class _MemoizedAsk:
    def ask(self):
        with memoized_beta_warps(self.cache) as store:
            point = super().ask()
        # Instrumentation stays outside the inference checkpoint, keeping its
        # full contents directly comparable with the unmodified T1 checkpoint.
        self.last_cache_statistics = store.statistics()
        return point


class MemoizedT1Search(_MemoizedAsk, ContinuousT1Search):
    pass


class MemoizedPrePostT1Search(_MemoizedAsk, ContinuousPrePostT1Search):
    pass

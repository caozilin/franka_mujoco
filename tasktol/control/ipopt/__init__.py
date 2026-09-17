"""Thin IPOPT integration for evaluating single-step NLP candidates."""

from .adapter import (
    IpoptAdapter,
    IpoptResult,
    IpoptSettings,
    IpoptUnavailableError,
)
from .validation import CandidateValidation, validate_candidate

__all__ = (
    "CandidateValidation",
    "IpoptAdapter",
    "IpoptResult",
    "IpoptSettings",
    "IpoptUnavailableError",
    "validate_candidate",
)

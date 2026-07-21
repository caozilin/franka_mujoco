"""Offline, reproducible RGB trajectory collection for manipulation tasks."""

from .collector import CollectionConfig, collect_batch

__all__ = ("CollectionConfig", "collect_batch")

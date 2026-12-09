"""Feature selection / dimensionality reduction (see docs/modules/features, ADR-006)."""

from robust_har.features.reduction import Reducer, ReductionConfig
from robust_har.features.selection import FeatureSelector, SelectionConfig

__all__ = ["FeatureSelector", "Reducer", "ReductionConfig", "SelectionConfig"]

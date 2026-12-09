"""Preprocessing: per-device standardization, outlier clipping, device discovery.

See docs/modules/preprocessing and ADR-004.
"""

from robust_har.preprocessing.clustering import ClusterConfig, DeviceAssignment, DeviceClusterer
from robust_har.preprocessing.domain import DomainStats, Scaling, standardize_by_domain
from robust_har.preprocessing.offset import OffsetConfig, OffsetCorrector

__all__ = [
    "ClusterConfig",
    "DeviceAssignment",
    "DeviceClusterer",
    "DomainStats",
    "OffsetConfig",
    "OffsetCorrector",
    "Scaling",
    "standardize_by_domain",
]

"""Defense modules for adversarial depth navigation — Kalman filtering, NIS gating, temporal/geometric consistency, robust filtering, and disagreement detection."""

from .per_sector_kalman_filter import SectorKalmanFilter
from .nis_anomaly_gate import NISGate, calibrate
from .temporal_geometric_consistency_checker import GroundPlaneCheck, WindowedClosingTest
from .student_t_robust_filter import StudentTDefense
from .depth_disagreement_detector import DisagreementDetector

__all__ = [
    "SectorKalmanFilter",
    "NISGate",
    "calibrate",
    "WindowedClosingTest",
    "GroundPlaneCheck",
    "StudentTDefense",
    "DisagreementDetector",
]
"""Lightweight CAD-to-real visual inspection package."""

from .loader import ComponentSpec, load_configuration
from .registration import align_cad_to_real, align_test_to_reference
from .detectors import InspectionResult, inspect_cad_to_real, inspect_reference_based
from .visualizer import render_annotated_outputs
from .exporter import export_results
from .dashboard import build_review_dashboard

__all__ = [
    "ComponentSpec",
    "InspectionResult",
    "load_configuration",
    "align_cad_to_real",
    "align_test_to_reference",
    "inspect_cad_to_real",
    "inspect_reference_based",
    "render_annotated_outputs",
    "export_results",
    "build_review_dashboard",
]

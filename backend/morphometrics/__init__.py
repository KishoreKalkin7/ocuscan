"""
Vascular Morphometric Analysis Engine
=======================================
Quantitative analysis of retinal vessel morphology.
Computes clinically validated biomarkers from vessel segmentation maps.

Modules:
- Tortuosity Index: Vessel curvature measurement
- Fractal Dimension: Vascular branching complexity (box-counting)
- Bifurcation Analysis: Branch point angles and Murray's law compliance

These metrics feed into the enhanced risk prediction model and
provide independent clinical biomarkers for:
- Cardiovascular disease risk
- Hypertension assessment
- Diabetes progression monitoring
- Stroke risk prediction
"""

from .tortuosity import TortuosityAnalyzer
from .fractal_analysis import FractalAnalyzer
from .bifurcation import BifurcationAnalyzer
from .vessel_calibre import VesselCalibreAnalyzer, microns_per_pixel, camera_fov_degrees

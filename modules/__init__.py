"""
Package modules pour la transformation faciale
"""

from .landmarks import detect_landmarks, FacialLandmarkDetector
from .eyes import feminize_eyes, enlarge_eyes
from .lips import feminize_lips, replace_lips_with_template
from .makeup import apply_makeup
from .hair import apply_female_hair
from .merge import merge_transformations, create_final_blend
from .utils import (
    load_image, save_image, resize_image,
    warp_affine, seamless_blend, alpha_blend,
    create_mask_from_polygon, adjust_brightness_contrast
)

__version__ = "1.0.0"
__author__ = "Face Feminization Team"
__all__ = [
    'detect_landmarks', 'FacialLandmarkDetector',
    'feminize_eyes', 'enlarge_eyes',
    'feminize_lips', 'replace_lips_with_template',
    'apply_makeup',
    'apply_female_hair',
    'merge_transformations', 'create_final_blend',
    'load_image', 'save_image', 'resize_image',
    'warp_affine', 'seamless_blend', 'alpha_blend',
    'create_mask_from_polygon', 'adjust_brightness_contrast'
]
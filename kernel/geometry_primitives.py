"""
Geometry primitives — spatial measurement tools pre-loaded into the kernel.
All functions operate on numpy arrays (HU or uint8) and return plain Python types.
"""

import numpy as np
import cv2
from scipy import ndimage
from typing import Optional


def threshold_segment(
    hu_array: np.ndarray,
    low_hu: float,
    high_hu: float,
) -> np.ndarray:
    """
    Create a binary mask where pixel HU values fall within [low_hu, high_hu].
    Useful HU ranges for cardiac CT:
      Blood / myocardium : 30 – 80 HU  (soft tissue)
      Contrast-enhanced  : 100 – 400 HU
      Fat                : -200 – -50 HU
      Lung               : -1000 – -300 HU
      Bone               : >300 HU
    """
    mask = ((hu_array >= low_hu) & (hu_array <= high_hu)).astype(np.uint8)
    return mask


def morphological_clean(
    mask: np.ndarray,
    open_iters: int = 2,
    close_iters: int = 3,
    kernel_size: int = 5,
) -> np.ndarray:
    """Remove noise and fill holes in a binary mask."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=open_iters)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iters)
    return mask


def find_contours_in_mask(mask: np.ndarray) -> list:
    """
    Find all external contours in a binary uint8 mask.
    Returns a list of contour arrays (OpenCV format).
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return list(contours)


def largest_contour(contours: list) -> Optional[np.ndarray]:
    """Return the largest contour by area, or None if list is empty."""
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def measure_area_cm2(
    contour: np.ndarray,
    pixel_spacing_mm: tuple[float, float] = (1.0, 1.0),
) -> float:
    """
    Measure the area enclosed by a contour in cm².
    pixel_spacing_mm: (row_spacing, col_spacing) in millimeters.
    """
    area_pixels = cv2.contourArea(contour)
    pixel_area_mm2 = pixel_spacing_mm[0] * pixel_spacing_mm[1]
    return area_pixels * pixel_area_mm2 / 100.0


def find_centroid(mask: np.ndarray) -> tuple[float, float]:
    """Return (row, col) centroid of the non-zero region in a mask."""
    cy, cx = ndimage.center_of_mass(mask)
    return float(cy), float(cx)


def bounding_box(mask: np.ndarray) -> dict:
    """
    Return the tight bounding box of the non-zero region.
    Keys: row_min, row_max, col_min, col_max, height_px, width_px
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any():
        return {"row_min": 0, "row_max": 0, "col_min": 0, "col_max": 0,
                "height_px": 0, "width_px": 0}
    r0, r1 = np.where(rows)[0][[0, -1]]
    c0, c1 = np.where(cols)[0][[0, -1]]
    return {
        "row_min": int(r0), "row_max": int(r1),
        "col_min": int(c0), "col_max": int(c1),
        "height_px": int(r1 - r0),
        "width_px": int(c1 - c0),
    }


def measure_distance_mm(
    point_a: tuple[float, float],
    point_b: tuple[float, float],
    pixel_spacing_mm: tuple[float, float] = (1.0, 1.0),
) -> float:
    """
    Euclidean distance between two (row, col) pixel points, in millimeters.
    pixel_spacing_mm: (row_spacing, col_spacing).
    """
    dr = (point_a[0] - point_b[0]) * pixel_spacing_mm[0]
    dc = (point_a[1] - point_b[1]) * pixel_spacing_mm[1]
    return float(np.sqrt(dr**2 + dc**2))


def cardiothoracic_ratio(cardiac_width_mm: float, thoracic_width_mm: float) -> float:
    """
    Cardiothoracic ratio (CTR) = cardiac_width / thoracic_width.
    Normal < 0.50; ≥ 0.50 suggests cardiomegaly.
    """
    if thoracic_width_mm == 0:
        return float("nan")
    return round(cardiac_width_mm / thoracic_width_mm, 3)


def get_hu_statistics(
    hu_array: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """
    Compute descriptive HU statistics within a masked region.
    Returns mean, std, min, max, and percentiles.
    """
    values = hu_array[mask > 0]
    if values.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None,
                "p5": None, "p50": None, "p95": None, "voxel_count": 0}
    return {
        "mean": round(float(np.mean(values)), 2),
        "std": round(float(np.std(values)), 2),
        "min": round(float(np.min(values)), 2),
        "max": round(float(np.max(values)), 2),
        "p5": round(float(np.percentile(values, 5)), 2),
        "p50": round(float(np.percentile(values, 50)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
        "voxel_count": int(values.size),
    }


def estimate_thoracic_width(mask: np.ndarray) -> int:
    """
    Estimate thoracic cavity width in pixels from a segmented lung/body mask.
    Returns the maximum horizontal span across all rows.
    """
    widths = []
    for row in mask:
        nonzero = np.where(row > 0)[0]
        if len(nonzero) >= 2:
            widths.append(int(nonzero[-1] - nonzero[0]))
    return max(widths) if widths else 0

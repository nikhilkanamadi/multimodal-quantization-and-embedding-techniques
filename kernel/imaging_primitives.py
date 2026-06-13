"""
Imaging primitives — pre-loaded into the stateful kernel's namespace.
The VLM agent calls these functions in generated code steps.
"""

import numpy as np
import pydicom
import os
import glob


def load_dicom(path: str) -> pydicom.Dataset:
    """Load a single DICOM file and return the Dataset."""
    ds = pydicom.dcmread(path)
    return ds


def get_pixel_array(ds: pydicom.Dataset) -> np.ndarray:
    """
    Extract pixel array from a DICOM dataset and convert to Hounsfield Units.
    Applies RescaleSlope and RescaleIntercept if present.
    """
    pixels = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return pixels * slope + intercept


def apply_ct_window(
    hu_array: np.ndarray,
    window_center: float,
    window_width: float,
) -> np.ndarray:
    """
    Apply CT windowing to an HU array, returning a uint8 image [0, 255].
    Standard windows:
      Cardiac soft tissue : WC=40,  WW=400
      Lung               : WC=-600, WW=1500
      Bone               : WC=400,  WW=1800
    """
    low = window_center - window_width / 2.0
    high = window_center + window_width / 2.0
    clipped = np.clip(hu_array, low, high)
    normalized = (clipped - low) / (high - low)
    return (normalized * 255).astype(np.uint8)


def apply_cardiac_window(hu_array: np.ndarray) -> np.ndarray:
    """Convenience: cardiac soft-tissue window (WC=40, WW=400)."""
    return apply_ct_window(hu_array, window_center=40, window_width=400)


def load_dicom_series(directory: str) -> tuple[list, np.ndarray]:
    """
    Load all DICOM files in a directory as an ordered 3-D volume.
    Returns (list_of_datasets, volume_array) sorted by ImagePositionPatient z.
    """
    paths = sorted(glob.glob(os.path.join(directory, "*.dcm")))
    if not paths:
        raise FileNotFoundError(f"No .dcm files found in {directory}")

    slices = [pydicom.dcmread(p) for p in paths]

    # Sort by z-position when available
    def z_key(ds):
        try:
            return float(ds.ImagePositionPatient[2])
        except AttributeError:
            return 0.0

    slices.sort(key=z_key)
    volume = np.stack([get_pixel_array(s) for s in slices], axis=0)
    return slices, volume


def get_slice_at(volume: np.ndarray, index: int) -> np.ndarray:
    """Return a single axial slice from a 3-D volume array."""
    if index < 0 or index >= volume.shape[0]:
        raise IndexError(f"Slice index {index} out of range [0, {volume.shape[0]-1}]")
    return volume[index]


def get_pixel_spacing(ds: pydicom.Dataset) -> tuple[float, float]:
    """Return (row_spacing_mm, col_spacing_mm) from the DICOM header."""
    spacing = getattr(ds, "PixelSpacing", [1.0, 1.0])
    return float(spacing[0]), float(spacing[1])


def dicom_metadata_summary(ds: pydicom.Dataset) -> dict:
    """Extract key header fields into a plain dict."""
    return {
        "PatientID": str(getattr(ds, "PatientID", "N/A")),
        "Modality": str(getattr(ds, "Modality", "N/A")),
        "SliceThickness_mm": float(getattr(ds, "SliceThickness", 0.0)),
        "PixelSpacing_mm": [float(v) for v in getattr(ds, "PixelSpacing", [1.0, 1.0])],
        "Rows": int(getattr(ds, "Rows", 0)),
        "Columns": int(getattr(ds, "Columns", 0)),
        "WindowCenter": float(getattr(ds, "WindowCenter", 40) if not isinstance(
            getattr(ds, "WindowCenter", 40), pydicom.multival.MultiValue
        ) else getattr(ds, "WindowCenter", [40])[0]),
        "WindowWidth": float(getattr(ds, "WindowWidth", 400) if not isinstance(
            getattr(ds, "WindowWidth", 400), pydicom.multival.MultiValue
        ) else getattr(ds, "WindowWidth", [400])[0]),
        "BitsAllocated": int(getattr(ds, "BitsAllocated", 16)),
        "RescaleSlope": float(getattr(ds, "RescaleSlope", 1.0)),
        "RescaleIntercept": float(getattr(ds, "RescaleIntercept", 0.0)),
    }

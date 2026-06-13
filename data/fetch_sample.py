"""
Fetch a sample cardiac CT DICOM for the demo.

Priority order:
  1. pydicom's built-in CT_small.dcm (always available after pip install pydicom)
  2. A known public DICOM sample from TCIA (requires internet)

Returns the absolute path to the .dcm file.
"""

from __future__ import annotations
import os
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent / "downloads"

# Public single-slice CT DICOM from OsiriX sample dataset (cardiac chest)
# Source: https://www.osirix-viewer.com/resources/dicom-image-library/
# This is a freely redistributable anonymised demo file.
SAMPLE_URL = (
    "https://github.com/cornerstonejs/cornerstoneWADOImageLoader"
    "/raw/master/testImages/CT1_J2KR"  # JPEG-2000 lossless CT slice
)

# Fallback: pydicom ships CT_small.dcm — a 128×128 CT slice (not cardiac, but
# structurally identical for demonstrating the pipeline)
def get_pydicom_builtin() -> str:
    import pydicom.data
    path = pydicom.data.get_testdata_file("CT_small.dcm")
    print(f"[fetch_sample] Using pydicom built-in: {path}")
    return str(path)


def fetch_tcia_sample(dest: Path) -> str:
    """
    Download a small public cardiac CT DICOM from TCIA open collections.
    Uses the TCIA REST API to grab one series instance.
    """
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / "cardiac_ct_sample.dcm"

    if out_path.exists():
        print(f"[fetch_sample] Using cached: {out_path}")
        return str(out_path)

    # TCIA open-access series: RIDER Lung CT (public, no auth needed)
    # We grab one SOP instance via the WADO-URI interface
    base = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
    series_url = (
        f"{base}/getFirstImageInfo"
        "?Collection=RIDER+Lung+CT"
    )

    try:
        print("[fetch_sample] Querying TCIA for a public DICOM instance …")
        with urllib.request.urlopen(series_url, timeout=10) as resp:
            import json
            info = json.loads(resp.read())
        sop_uid = info[0]["sopUID"]
        series_uid = info[0]["seriesUID"]
        study_uid = info[0]["studyUID"]

        wado_url = (
            f"{base}/getImage?sopInstanceUID={sop_uid}"
            f"&seriesInstanceUID={series_uid}&studyInstanceUID={study_uid}"
        )
        print(f"[fetch_sample] Downloading DICOM from TCIA …")
        urllib.request.urlretrieve(wado_url, str(out_path))
        print(f"[fetch_sample] Saved → {out_path}")
        return str(out_path)

    except Exception as e:
        print(f"[fetch_sample] TCIA download failed ({e}) — falling back to pydicom built-in.")
        return get_pydicom_builtin()


def get_sample_dicom(prefer_download: bool = False) -> str:
    """
    Return the path to a sample DICOM file.

    Parameters
    ----------
    prefer_download : bool
        True  → try to download a richer TCIA sample first
        False → use pydicom's built-in CT_small.dcm (default, always works)
    """
    if prefer_download:
        return fetch_tcia_sample(DATA_DIR)
    return get_pydicom_builtin()


if __name__ == "__main__":
    path = get_sample_dicom(prefer_download=False)
    print(f"DICOM path: {path}")

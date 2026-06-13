"""
VLMAgent — generates executable Python code steps for spatial reasoning.

In mock mode: returns pre-scripted, realistic code that actually runs against
the DICOM data — demonstrating the SpatialClaw iterative reasoning pattern.

To switch to real Gemini:
  agent = VLMAgent(use_mock=False, api_key="YOUR_GEMINI_API_KEY")

The real Gemini path uses gemini-2.5-flash with vision — pass observation
text + optionally the latest figure bytes for multimodal reasoning.
"""

from __future__ import annotations
import base64
from pathlib import Path
from typing import Optional


# ─── Mock reasoning steps for cardiac CT spatial analysis ────────────────────
# Each step is a tuple: (description, python_code_string)
# The code uses the primitives pre-loaded in StatefulKernel.

_MOCK_STEPS: list[tuple[str, str]] = [
    # ── Step 1: Inspect DICOM headers ─────────────────────────────────────────
    (
        "Load DICOM and inspect metadata to understand scan parameters",
        """\
ds = load_dicom(DICOM_PATH)
meta = dicom_metadata_summary(ds)
hu = get_pixel_array(ds)
pixel_spacing = get_pixel_spacing(ds)

print("=== DICOM Metadata ===")
for k, v in meta.items():
    print(f"  {k}: {v}")
print(f"\\nHU array shape : {hu.shape}")
print(f"HU range       : [{hu.min():.1f}, {hu.max():.1f}]")
print(f"Pixel spacing  : {pixel_spacing[0]:.3f} mm x {pixel_spacing[1]:.3f} mm")

return {"meta": meta, "hu_shape": hu.shape, "hu_range": [float(hu.min()), float(hu.max())]}
""",
    ),

    # ── Step 2: Visualise with cardiac window ─────────────────────────────────
    (
        "Apply cardiac CT window and visualise raw vs windowed slice",
        """\
windowed = apply_cardiac_window(hu)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(hu, cmap="gray")
axes[0].set_title("Raw HU values")
axes[0].axis("off")

axes[1].imshow(windowed, cmap="gray")
axes[1].set_title("Cardiac window (WC=40, WW=400)")
axes[1].axis("off")

plt.suptitle("Cardiac CT — Step 2: Windowing", fontsize=13, fontweight="bold")
plt.tight_layout()

print("Cardiac window applied.")
print(f"Windowed image range: [{windowed.min()}, {windowed.max()}]")
""",
    ),

    # ── Step 3: Segment soft-tissue / cardiac region ──────────────────────────
    (
        "Segment soft-tissue region (HU 20–80) as cardiac candidate mask",
        """\
import cv2

# Broad soft-tissue range: -150 to 250 HU captures muscle, blood, fat edges
# Narrows to 20–90 HU on real cardiac CT; wider range keeps demo robust
soft_mask = threshold_segment(hu, low_hu=-150, high_hu=250)
soft_mask = morphological_clean(soft_mask, open_iters=2, close_iters=4, kernel_size=7)

# Restrict to central 70% to reduce chest-wall and table contamination
rows, cols = soft_mask.shape
r0, r1 = int(rows * 0.15), int(rows * 0.85)
c0, c1 = int(cols * 0.15), int(cols * 0.85)
central_mask = np.zeros_like(soft_mask)
central_mask[r0:r1, c0:c1] = soft_mask[r0:r1, c0:c1]

contours = find_contours_in_mask(central_mask)
cardiac_contour = largest_contour(contours)

overlay = cv2.cvtColor(windowed, cv2.COLOR_GRAY2RGB)
if cardiac_contour is not None:
    cv2.drawContours(overlay, [cardiac_contour], -1, (255, 80, 80), 2)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(windowed, cmap="gray")
axes[0].set_title("Windowed CT (WC=40, WW=400)")
axes[0].axis("off")
axes[1].imshow(overlay)
axes[1].set_title("Soft-tissue contour (HU -150–250)")
axes[1].axis("off")

plt.suptitle("Step 3: Soft-tissue segmentation", fontsize=13, fontweight="bold")
plt.tight_layout()

n_contours = len(contours)
largest_area = cv2.contourArea(cardiac_contour) if cardiac_contour is not None else 0
print(f"Contours found   : {n_contours}")
print(f"Largest area (px): {largest_area:.0f}")
print(f"Contour found    : {'Yes' if cardiac_contour is not None else 'No — empty mask'}")
""",
    ),

    # ── Step 4: Spatial measurements ─────────────────────────────────────────
    (
        "Measure cardiac region geometry: area, centroid, bounding box, CTR estimate",
        """\
import cv2
import numpy as np

# Build filled mask from the cardiac contour
cardiac_mask = np.zeros(hu.shape, dtype=np.uint8)
if cardiac_contour is not None:
    cv2.drawContours(cardiac_mask, [cardiac_contour], -1, 1, thickness=cv2.FILLED)

# Area
area_cm2 = measure_area_cm2(cardiac_contour, pixel_spacing) if cardiac_contour is not None else 0.0

# Centroid
cy, cx = find_centroid(cardiac_mask)

# Bounding box
bbox = bounding_box(cardiac_mask)
cardiac_width_mm = bbox["width_px"] * pixel_spacing[1]

# HU stats inside mask
hu_stats = get_hu_statistics(hu, cardiac_mask)

# Thoracic width estimate (body boundary at HU > -200)
body_mask = threshold_segment(hu, low_hu=-200, high_hu=3000)
body_mask = morphological_clean(body_mask, open_iters=1, close_iters=5, kernel_size=11)
thoracic_w_px = estimate_thoracic_width(body_mask)
thoracic_width_mm = thoracic_w_px * pixel_spacing[1]

ctr = cardiothoracic_ratio(cardiac_width_mm, thoracic_width_mm)

print("=== Spatial Measurements ===")
print(f"  Cardiac region area    : {area_cm2:.2f} cm²")
print(f"  Centroid (row, col)    : ({cy:.1f}, {cx:.1f})")
print(f"  Bounding box           : {bbox}")
print(f"  Cardiac width          : {cardiac_width_mm:.1f} mm")
print(f"  Thoracic width         : {thoracic_width_mm:.1f} mm")
print(f"  Cardiothoracic ratio   : {ctr:.3f}  ({'NORMAL' if ctr < 0.5 else 'ELEVATED — possible cardiomegaly'})")
print(f"\\n=== HU Statistics (cardiac region) ===")
for k, v in hu_stats.items():
    print(f"  {k}: {v}")

measurements = {
    "area_cm2": area_cm2,
    "centroid": (cy, cx),
    "bbox": bbox,
    "cardiac_width_mm": cardiac_width_mm,
    "thoracic_width_mm": thoracic_width_mm,
    "ctr": ctr,
    "hu_stats": hu_stats,
}
return measurements
""",
    ),

    # ── Step 5: Annotated summary figure ──────────────────────────────────────
    (
        "Produce annotated visualisation with all spatial findings overlaid",
        """\
import cv2
import numpy as np

overlay = cv2.cvtColor(windowed, cv2.COLOR_GRAY2RGB)

# Draw cardiac contour
if cardiac_contour is not None:
    cv2.drawContours(overlay, [cardiac_contour], -1, (255, 80, 80), 2)

# Draw centroid (guard against NaN when mask was empty)
cy_f, cx_f = measurements["centroid"]
if cy_f == cy_f and cx_f == cx_f:   # NaN check
    cy_i, cx_i = int(cy_f), int(cx_f)
    cv2.circle(overlay, (cx_i, cy_i), 6, (80, 255, 80), -1)

# Draw bounding box
bb = measurements["bbox"]
cv2.rectangle(overlay,
              (bb["col_min"], bb["row_min"]),
              (bb["col_max"], bb["row_max"]),
              (80, 180, 255), 2)

fig, ax = plt.subplots(figsize=(8, 8))
ax.imshow(overlay)
ax.axis("off")

ctr_val = measurements["ctr"]
ctr_label = f"CTR: {ctr_val:.3f} ({'Normal' if ctr_val < 0.5 else 'Elevated'})"

ax.set_title(
    f"Cardiac CT — Spatial Analysis\\n"
    f"Area: {measurements['area_cm2']:.2f} cm²  |  {ctr_label}\\n"
    f"Cardiac W: {measurements['cardiac_width_mm']:.1f} mm  |  Thoracic W: {measurements['thoracic_width_mm']:.1f} mm",
    fontsize=11,
)

from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend = [
    Patch(facecolor=(1, 0.31, 0.31), label="Cardiac contour"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=(0.31, 1, 0.31),
           markersize=8, label="Centroid"),
    Patch(edgecolor=(0.31, 0.71, 1), facecolor="none", label="Bounding box"),
]
ax.legend(handles=legend, loc="lower right", fontsize=9)
plt.tight_layout()

print("Annotated figure saved.")
print(f"Final CTR: {ctr_val:.3f}")
""",
    ),

    # ── Step 6: Feature vector for embedding ─────────────────────────────────
    (
        "Build structured feature vector for Gemini Embedding ingestion",
        """\
import numpy as np

m = measurements
hs = m["hu_stats"]

features = {
    "modality": "cardiac_ct",
    "area_cm2": m["area_cm2"],
    "ctr": m["ctr"],
    "cardiac_width_mm": m["cardiac_width_mm"],
    "thoracic_width_mm": m["thoracic_width_mm"],
    "centroid_row": m["centroid"][0],
    "centroid_col": m["centroid"][1],
    "hu_mean": hs["mean"],
    "hu_std": hs["std"],
    "hu_p5": hs["p5"],
    "hu_p50": hs["p50"],
    "hu_p95": hs["p95"],
    "voxel_count": hs["voxel_count"],
}

# Normalised feature vector for downstream embedding / retrieval
keys = ["area_cm2", "ctr", "cardiac_width_mm", "thoracic_width_mm",
        "hu_mean", "hu_std", "hu_p50"]
vec = np.array([features[k] if features[k] is not None else 0.0 for k in keys],
               dtype=np.float32)
vec_norm = vec / (np.linalg.norm(vec) + 1e-8)

print("=== Embedding Feature Vector ===")
for k, v in features.items():
    print(f"  {k}: {v}")
print(f"\\nNormalised vector ({len(vec_norm)}D): {np.round(vec_norm, 4)}")

# Text description for Gemini Embedding text path
text_description = (
    f"Cardiac CT scan. Estimated cardiac area {features['area_cm2']:.2f} cm². "
    f"Cardiothoracic ratio {features['ctr']:.3f} "
    f"({'normal' if features['ctr'] < 0.5 else 'elevated, possible cardiomegaly'}). "
    f"Mean myocardial HU {features['hu_mean']} ± {features['hu_std']}. "
    f"Cardiac width {features['cardiac_width_mm']:.1f} mm, "
    f"thoracic width {features['thoracic_width_mm']:.1f} mm."
)
print(f"\\nText description for embedding:\\n  {text_description}")

return {"features": features, "vector": vec_norm.tolist(), "text_description": text_description}
""",
    ),
]


class VLMAgent:
    """
    Vision-Language Model agent that generates code steps for spatial reasoning.

    Parameters
    ----------
    use_mock : bool
        True  → use pre-scripted steps (no API key required)
        False → call real Gemini API (requires api_key)
    api_key : str | None
        Gemini API key — only needed when use_mock=False
    model : str
        Gemini model ID to use for real calls
    """

    def __init__(
        self,
        use_mock: bool = True,
        api_key: Optional[str] = None,
        model: str = "gemini-2.5-flash",
    ):
        self.use_mock = use_mock
        self.api_key = api_key
        self.model = model
        self._step_index = 0
        self._client = None

        if not use_mock:
            self._init_gemini()

    def _init_gemini(self) -> None:
        try:
            import google.generativeai as genai  # type: ignore
            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel(self.model)
            print(f"[VLMAgent] Connected to Gemini model: {self.model}")
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. "
                "Run: pip install google-generativeai"
            )

    def has_next_step(self) -> bool:
        if self.use_mock:
            return self._step_index < len(_MOCK_STEPS)
        return True  # real model decides when done

    def generate_code_step(
        self,
        task: str,
        observations: list[dict],
        figure_path: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Generate the next code step.

        Returns
        -------
        (description, python_code) tuple
        """
        if self.use_mock:
            return self._mock_step()
        return self._gemini_step(task, observations, figure_path)

    def _mock_step(self) -> tuple[str, str]:
        if self._step_index >= len(_MOCK_STEPS):
            return ("DONE", "")
        desc, code = _MOCK_STEPS[self._step_index]
        self._step_index += 1
        return desc, code

    def _gemini_step(
        self,
        task: str,
        observations: list[dict],
        figure_path: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Call Gemini with the task description + all prior observations,
        optionally including the latest figure as an image.
        """
        system_prompt = (
            "You are a medical imaging spatial reasoning agent. "
            "You have access to a Python kernel with these primitives already imported:\n"
            "  Imaging: load_dicom, get_pixel_array, apply_ct_window, apply_cardiac_window, "
            "           get_pixel_spacing, dicom_metadata_summary\n"
            "  Geometry: threshold_segment, morphological_clean, find_contours_in_mask, "
            "            largest_contour, measure_area_cm2, find_centroid, bounding_box, "
            "            measure_distance_mm, cardiothoracic_ratio, get_hu_statistics, "
            "            estimate_thoracic_width\n"
            "  Libraries: np (numpy), plt (matplotlib.pyplot), cv2 (opencv)\n"
            "  Variable: DICOM_PATH (str) — path to the DICOM file\n\n"
            "Variables assigned in previous steps are available. "
            "Generate ONLY the next Python code step as a plain code block. "
            "End each step with 'return <result_dict>' if it produces measurements. "
            "Write 'DONE' (no code) when the analysis is complete."
        )

        history = "\n\n".join(
            f"Step {o['step']}:\nCode:\n{o['code']}\nOutput:\n{o.get('stdout','')}"
            for o in observations
        )
        prompt = (
            f"Task: {task}\n\n"
            f"Prior steps:\n{history or 'None yet'}\n\n"
            "Generate the next code step:"
        )

        parts = [prompt]

        # Attach the most recent figure for visual grounding
        if figure_path and Path(figure_path).exists():
            with open(figure_path, "rb") as f:
                img_bytes = f.read()
            parts.append({
                "mime_type": "image/png",
                "data": base64.b64encode(img_bytes).decode(),
            })

        response = self._client.generate_content(
            [system_prompt] + parts
        )
        raw = response.text.strip()

        if raw.upper().startswith("DONE"):
            return "DONE", ""

        # Strip markdown code fences if present
        if raw.startswith("```python"):
            raw = raw[9:]
        if raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]

        return "Gemini-generated step", raw.strip()

"""
StatefulKernel — the core of the SpatialClaw-inspired execution model.

The VLM agent generates Python code strings. This kernel:
  1. Executes them inside a persistent namespace (state carries across steps)
  2. Captures stdout, stderr, and return values
  3. Returns a structured Observation back to the agent
  4. Saves matplotlib figures as PNG files for inspection
"""

import io
import sys
import traceback
import textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any

# Import all primitives so they're available in the kernel namespace
from kernel.imaging_primitives import (
    load_dicom, get_pixel_array, apply_ct_window,
    apply_cardiac_window, load_dicom_series, get_slice_at,
    get_pixel_spacing, dicom_metadata_summary,
)
from kernel.geometry_primitives import (
    threshold_segment, morphological_clean, find_contours_in_mask,
    largest_contour, measure_area_cm2, find_centroid, bounding_box,
    measure_distance_mm, cardiothoracic_ratio, get_hu_statistics,
    estimate_thoracic_width,
)


class Observation:
    """Structured result returned after each code execution step."""

    def __init__(
        self,
        step: int,
        code: str,
        stdout: str,
        stderr: str,
        return_value: Any,
        figures: list[str],
        success: bool,
    ):
        self.step = step
        self.code = code
        self.stdout = stdout
        self.stderr = stderr
        self.return_value = return_value
        self.figures = figures     # paths to saved PNG files
        self.success = success

    def summary(self) -> str:
        lines = [f"[Step {self.step}] {'OK' if self.success else 'ERROR'}"]
        if self.stdout.strip():
            lines.append(f"  stdout:\n{textwrap.indent(self.stdout.strip(), '    ')}")
        if self.stderr.strip():
            lines.append(f"  stderr:\n{textwrap.indent(self.stderr.strip(), '    ')}")
        if self.return_value is not None:
            lines.append(f"  return: {self.return_value}")
        if self.figures:
            lines.append(f"  figures: {self.figures}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "code": self.code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "return_value": str(self.return_value) if self.return_value is not None else None,
            "figures": self.figures,
            "success": self.success,
        }


class StatefulKernel:
    """
    Persistent Python execution environment.

    All imaging and geometry primitives are pre-loaded.
    Variables assigned in one step are available in subsequent steps —
    this mirrors the stateful kernel concept from SpatialClaw.
    """

    def __init__(self, output_dir: str = "outputs"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._step_counter = 0
        self._figures_saved: list[str] = []

        # Persistent namespace shared across all code steps
        self._ns: dict = {
            # Imaging primitives
            "load_dicom": load_dicom,
            "get_pixel_array": get_pixel_array,
            "apply_ct_window": apply_ct_window,
            "apply_cardiac_window": apply_cardiac_window,
            "load_dicom_series": load_dicom_series,
            "get_slice_at": get_slice_at,
            "get_pixel_spacing": get_pixel_spacing,
            "dicom_metadata_summary": dicom_metadata_summary,
            # Geometry primitives
            "threshold_segment": threshold_segment,
            "morphological_clean": morphological_clean,
            "find_contours_in_mask": find_contours_in_mask,
            "largest_contour": largest_contour,
            "measure_area_cm2": measure_area_cm2,
            "find_centroid": find_centroid,
            "bounding_box": bounding_box,
            "measure_distance_mm": measure_distance_mm,
            "cardiothoracic_ratio": cardiothoracic_ratio,
            "get_hu_statistics": get_hu_statistics,
            "estimate_thoracic_width": estimate_thoracic_width,
            # Standard libs available to generated code
            "np": np,
            "plt": plt,
            # Will be populated by user / orchestrator
            "DICOM_PATH": None,
        }

    def set_variable(self, name: str, value: Any) -> None:
        """Inject a variable into the kernel namespace (e.g., DICOM_PATH)."""
        self._ns[name] = value

    def get_variable(self, name: str) -> Any:
        return self._ns.get(name)

    def execute(self, code: str) -> Observation:
        """
        Execute a code string in the persistent namespace.
        Captures stdout/stderr, saves any matplotlib figures, and returns an Observation.

        Variables assigned in this step remain in the namespace for future steps.
        `return <expr>` at the top level is rewritten to `__result__ = <expr>` so
        code can declare a result without triggering a SyntaxError.
        """
        import re

        self._step_counter += 1
        step = self._step_counter

        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        return_value = None
        figures: list[str] = []
        success = True

        # Rewrite bare `return <expr>` → `__result__ = <expr>` so the code can
        # be executed at module level while still declaring a result value.
        # Only replaces `return` at the start of a line (after optional whitespace).
        runnable = re.sub(r"^(\s*)return\b", r"\1__result__ =", code, flags=re.MULTILINE)
        self._ns["__result__"] = None

        plt.close("all")  # reset figure state before each step

        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = stdout_capture
        sys.stderr = stderr_capture

        try:
            exec(runnable, self._ns)  # noqa: S102
            return_value = self._ns.pop("__result__", None)

            # Save any matplotlib figures produced during this step
            for i, fig in enumerate(map(plt.figure, plt.get_fignums())):
                fig_path = str(self._output_dir / f"step{step:02d}_fig{i+1}.png")
                fig.savefig(fig_path, dpi=120, bbox_inches="tight")
                figures.append(fig_path)
                plt.close(fig)

        except Exception:
            success = False
            sys.stderr.write(traceback.format_exc())
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

        self._figures_saved.extend(figures)

        return Observation(
            step=step,
            code=code,
            stdout=stdout_capture.getvalue(),
            stderr=stderr_capture.getvalue(),
            return_value=return_value,
            figures=figures,
            success=success,
        )

    def all_figures(self) -> list[str]:
        return list(self._figures_saved)

    def namespace_keys(self) -> list[str]:
        """Return user-defined variable names in the namespace (excluding builtins)."""
        builtins = {
            "load_dicom", "get_pixel_array", "apply_ct_window", "apply_cardiac_window",
            "load_dicom_series", "get_slice_at", "get_pixel_spacing", "dicom_metadata_summary",
            "threshold_segment", "morphological_clean", "find_contours_in_mask",
            "largest_contour", "measure_area_cm2", "find_centroid", "bounding_box",
            "measure_distance_mm", "cardiothoracic_ratio", "get_hu_statistics",
            "estimate_thoracic_width", "np", "plt", "DICOM_PATH",
        }
        return [k for k in self._ns if k not in builtins and not k.startswith("__")]

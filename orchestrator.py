"""
SpatialReasoningOrchestrator — the main loop tying everything together.

Implements the combined Gemini Embedding 2 + SpatialClaw architecture:

  1. VLMAgent generates a Python code step
  2. StatefulKernel executes it and returns an Observation
  3. Observation is fed back to VLMAgent for the next step
  4. After all steps, EmbeddingAgent embeds the findings
  5. EmbeddingQuantizer compresses the embedding (float32 → int8 → binary)
  6. SpatialVQ maps the geometry features to a discrete phenotype token
  7. Compressed embedding indexed for cross-modal retrieval
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Optional

from kernel.stateful_kernel import StatefulKernel, Observation
from agents.vlm_agent import VLMAgent
from agents.embedding_agent import EmbeddingAgent
from quantization.embedding_quantizer import EmbeddingQuantizer
from quantization.spatial_vq import SpatialVectorQuantizer


DIVIDER = "─" * 70


class OrchestrationResult:
    """Final result of a completed orchestration run."""

    def __init__(
        self,
        task: str,
        dicom_path: str,
        observations: list[Observation],
        measurements: Optional[dict],
        embedding: Optional[list[float]],
        embedding_summary: Optional[dict],
        quantized_embeddings: Optional[dict],
        vq_result: Optional[dict],
        figures: list[str],
        elapsed_sec: float,
    ):
        self.task = task
        self.dicom_path = dicom_path
        self.observations = observations
        self.measurements = measurements
        self.embedding = embedding
        self.embedding_summary = embedding_summary
        self.quantized_embeddings = quantized_embeddings
        self.vq_result = vq_result
        self.figures = figures
        self.elapsed_sec = elapsed_sec

    def print_summary(self) -> None:
        print(f"\n{'═'*70}")
        print("  ORCHESTRATION COMPLETE")
        print(f"{'═'*70}")
        print(f"  Task        : {self.task}")
        print(f"  DICOM       : {self.dicom_path}")
        print(f"  Steps run   : {len(self.observations)}")
        print(f"  Elapsed     : {self.elapsed_sec:.2f}s")
        print(f"  Figures     : {len(self.figures)} saved")
        if self.figures:
            for f in self.figures:
                print(f"    → {f}")
        if self.measurements:
            print(f"\n  Key Measurements:")
            m = self.measurements
            print(f"    Area             : {m.get('area_cm2', 'N/A'):.2f} cm²")
            print(f"    CTR              : {m.get('ctr', 'N/A'):.3f}")
            print(f"    Cardiac width    : {m.get('cardiac_width_mm', 'N/A'):.1f} mm")
            print(f"    Thoracic width   : {m.get('thoracic_width_mm', 'N/A'):.1f} mm")
            ctr = m.get("ctr", 0)
            flag = "Normal" if ctr < 0.5 else "ELEVATED — possible cardiomegaly"
            print(f"    CTR assessment   : {flag}")
        if self.embedding_summary:
            print(f"\n  Embedding (Gemini Embedding 2 style):")
            for k, v in self.embedding_summary.items():
                print(f"    {k}: {v}")
        if self.quantized_embeddings:
            print(f"\n  Embedding Quantization:")
            orig = self.quantized_embeddings["float32"]["bytes"]
            for level, info in self.quantized_embeddings.items():
                comp = f"{orig / info['bytes']:.1f}×"
                print(f"    {level:<14} dim={info['dim']:>5}  "
                      f"bytes={info['bytes']:>6}  compression={comp}")
        if self.vq_result:
            print(f"\n  Spatial VQ Token:")
            print(f"    Code index     : {self.vq_result['code_idx']}")
            print(f"    Phenotype      : {self.vq_result['phenotype_label']}")
            print(f"    Recon. error   : {self.vq_result['reconstruction_error']}")
        print(f"{'═'*70}\n")

    def save_json(self, path: str) -> None:
        """Serialize non-tensor results to JSON for downstream use."""
        quant_serialisable = None
        if self.quantized_embeddings:
            quant_serialisable = {
                level: {
                    "bytes": info["bytes"],
                    "dim": info["dim"],
                }
                for level, info in self.quantized_embeddings.items()
            }
        data = {
            "task": self.task,
            "dicom_path": self.dicom_path,
            "steps": [o.to_dict() for o in self.observations],
            "measurements": self.measurements,
            "embedding_summary": self.embedding_summary,
            "embedding_quantization": quant_serialisable,
            "spatial_vq": self.vq_result,
            "figures": self.figures,
            "elapsed_sec": self.elapsed_sec,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        print(f"[Orchestrator] Results saved → {path}")


class SpatialReasoningOrchestrator:
    """
    Drives the VLM → Kernel → Observation → VLM loop.

    Parameters
    ----------
    vlm_agent     : VLMAgent
    embedding_agent : EmbeddingAgent
    kernel        : StatefulKernel
    verbose       : bool — print step-by-step progress
    """

    def __init__(
        self,
        vlm_agent: VLMAgent,
        embedding_agent: EmbeddingAgent,
        kernel: StatefulKernel,
        verbose: bool = True,
    ):
        self.vlm = vlm_agent
        self.emb = embedding_agent
        self.kernel = kernel
        self.verbose = verbose

    def run(
        self,
        task: str,
        dicom_path: str,
        max_steps: int = 8,
        scan_id: Optional[str] = None,
    ) -> OrchestrationResult:
        """
        Run the full spatial reasoning + embedding pipeline on a DICOM file.

        Parameters
        ----------
        task       : Natural-language description of what to analyse
        dicom_path : Absolute path to the .dcm file
        max_steps  : Safety cap on number of code steps
        scan_id    : Identifier for indexing this scan in the embedding store
        """
        start = time.time()
        observations: list[Observation] = []
        measurements: Optional[dict] = None
        embedding: Optional[list[float]] = None
        text_description: Optional[str] = None

        # Inject the DICOM path into the kernel so generated code can use it
        self.kernel.set_variable("DICOM_PATH", dicom_path)

        if self.verbose:
            print(f"\n{DIVIDER}")
            print(f"  TASK: {task}")
            print(f"  FILE: {dicom_path}")
            print(DIVIDER)

        step_count = 0
        while self.vlm.has_next_step() and step_count < max_steps:
            # ── 1. Ask VLM for next code step ─────────────────────────────
            latest_fig = observations[-1].figures[-1] if (
                observations and observations[-1].figures
            ) else None

            description, code = self.vlm.generate_code_step(
                task=task,
                observations=[o.to_dict() for o in observations],
                figure_path=latest_fig,
            )

            if description == "DONE" or not code.strip():
                if self.verbose:
                    print(f"\n[Orchestrator] VLM signalled completion.")
                break

            if self.verbose:
                print(f"\n{DIVIDER}")
                print(f"  Step {step_count + 1}: {description}")
                print(DIVIDER)
                print("  [Code]\n" + "\n".join(f"  {l}" for l in code.strip().splitlines()))
                print()

            # ── 2. Execute code in stateful kernel ─────────────────────────
            obs = self.kernel.execute(code)
            observations.append(obs)
            step_count += 1

            if self.verbose:
                print("  [Observation]")
                if obs.stdout.strip():
                    for line in obs.stdout.strip().splitlines():
                        print(f"  {line}")
                if not obs.success:
                    print(f"  [ERROR] {obs.stderr.strip()[:300]}")
                if obs.figures:
                    for fig in obs.figures:
                        print(f"  [Figure saved] {fig}")

            # ── 3. Extract measurements if step returned them ─────────────
            if obs.success and obs.return_value is not None:
                rv = obs.return_value
                if isinstance(rv, dict):
                    if "area_cm2" in rv:
                        measurements = rv
                    elif "features" in rv:
                        measurements = rv.get("features")
                        text_description = rv.get("text_description")

        # ── 4. Embed the findings (Gemini Embedding 2 layer) ──────────────
        if self.verbose:
            print(f"\n{DIVIDER}")
            print("  EMBEDDING PHASE (Gemini Embedding 2 style)")
            print(DIVIDER)

        emb_summary = None
        quantized_embeddings = None
        vq_result = None

        if text_description and measurements:
            embedding = self.emb.embed_text(text_description)
            emb_summary = self.emb.embedding_summary(embedding)

            _id = scan_id or Path(dicom_path).stem
            self.emb.index_scan(
                scan_id=_id,
                features=measurements,
                text_description=text_description,
                embedding=embedding,
            )

            # ── 5. Quantize the embedding ──────────────────────────────────
            if self.verbose:
                print(f"\n{DIVIDER}")
                print("  QUANTIZATION PHASE")
                print(DIVIDER)

            eq = EmbeddingQuantizer(matryoshka_dim=768)
            quantized_embeddings = eq.quantize_all(embedding)
            eq.print_report(quantized_embeddings)

            # ── 6. Spatial VQ — discrete phenotype token ───────────────────
            if self.verbose:
                print(f"\n{DIVIDER}")
                print("  SPATIAL VECTOR QUANTIZATION")
                print(DIVIDER)

            svq = SpatialVectorQuantizer(n_codes=8)
            svq.fit_synthetic(n_samples=128)
            svq.print_codebook()

            vq_result = svq.quantize(measurements)
            svq.print_quantization_result(vq_result)

        else:
            if self.verbose:
                print("  [Embedding] No structured measurements to embed yet.")

        elapsed = time.time() - start

        result = OrchestrationResult(
            task=task,
            dicom_path=dicom_path,
            observations=observations,
            measurements=measurements,
            embedding=embedding,
            embedding_summary=emb_summary,
            quantized_embeddings=quantized_embeddings,
            vq_result=vq_result,
            figures=self.kernel.all_figures(),
            elapsed_sec=elapsed,
        )

        if self.verbose:
            result.print_summary()

        return result

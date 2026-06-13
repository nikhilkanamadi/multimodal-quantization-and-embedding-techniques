"""
main.py — Cardiac CT Spatial Reasoning Demo
============================================

Demonstrates the combined Gemini Embedding 2 + SpatialClaw architecture
applied to a cardiac CT DICOM.

Usage
-----
  # Mock mode (no API key required):
  python main.py

  # Real Gemini mode:
  python main.py --api-key YOUR_GEMINI_API_KEY

  # Download a richer TCIA sample instead of the pydicom built-in:
  python main.py --download

Architecture
------------
  VLMAgent (mock / Gemini 2.5 Flash)
      ↓ generates Python code steps
  StatefulKernel
      ↓ executes code, returns Observations
  SpatialReasoningOrchestrator
      ↓ loops VLM ↔ Kernel until complete
  EmbeddingAgent (mock / gemini-embedding-001)
      ↓ embeds findings into unified space
  In-memory index
      ↓ enables cross-modal retrieval of similar scans
"""

import argparse
import sys
from pathlib import Path

# ── make sure project root is on the path ──────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from data.fetch_sample import get_sample_dicom
from kernel.stateful_kernel import StatefulKernel
from agents.vlm_agent import VLMAgent
from agents.embedding_agent import EmbeddingAgent
from orchestrator import SpatialReasoningOrchestrator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cardiac CT Spatial Reasoning Demo")
    p.add_argument("--api-key", default=None,
                   help="Gemini API key (enables real VLM + Embedding calls)")
    p.add_argument("--download", action="store_true",
                   help="Download a TCIA sample DICOM instead of using pydicom built-in")
    p.add_argument("--dicom", default=None,
                   help="Path to your own DICOM file (overrides --download)")
    p.add_argument("--output-dir", default="outputs",
                   help="Directory for saved figures and JSON results")
    p.add_argument("--max-steps", type=int, default=6,
                   help="Maximum reasoning steps")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    use_mock = args.api_key is None

    print("\n" + "═" * 70)
    print("  Cardiac CT Spatial Reasoning")
    print("  Gemini Embedding 2  +  SpatialClaw  (Combined Architecture)")
    print("═" * 70)
    print(f"  Mode        : {'MOCK (no API key)' if use_mock else 'REAL (Gemini API)'}")

    # ── 1. Get sample DICOM ────────────────────────────────────────────────
    if args.dicom:
        dicom_path = args.dicom
        print(f"  DICOM       : {dicom_path} (user-provided)")
    else:
        print(f"  DICOM       : {'downloading from TCIA' if args.download else 'pydicom built-in'}")
        dicom_path = get_sample_dicom(prefer_download=args.download)

    print(f"  Output dir  : {args.output_dir}/")
    print("═" * 70 + "\n")

    # ── 2. Initialise components ───────────────────────────────────────────
    kernel = StatefulKernel(output_dir=args.output_dir)

    vlm = VLMAgent(
        use_mock=use_mock,
        api_key=args.api_key,
        model="gemini-2.5-flash",
    )

    emb = EmbeddingAgent(
        use_mock=use_mock,
        api_key=args.api_key,
        output_dimensionality=768,   # Matryoshka truncation for efficiency
    )

    orchestrator = SpatialReasoningOrchestrator(
        vlm_agent=vlm,
        embedding_agent=emb,
        kernel=kernel,
        verbose=True,
    )

    # ── 3. Run the spatial reasoning pipeline ─────────────────────────────
    task = (
        "Analyse this cardiac CT slice: "
        "apply appropriate windowing, segment the cardiac region, "
        "measure the cardiothoracic ratio and cardiac area, "
        "flag any signs of cardiomegaly, "
        "then produce an embedding of the findings for retrieval."
    )

    result = orchestrator.run(
        task=task,
        dicom_path=dicom_path,
        max_steps=args.max_steps,
        scan_id="demo_cardiac_ct_001",
    )

    # ── 4. Demo: cross-modal retrieval with a second synthetic query ───────
    if result.embedding:
        print("\n" + "─" * 70)
        print("  RETRIEVAL DEMO — query with a modified embedding")
        print("─" * 70)

        import numpy as np
        query = np.array(result.embedding, dtype=np.float32)
        noise = np.random.default_rng(42).standard_normal(len(query)).astype(np.float32) * 0.05
        noisy_query = query + noise
        noisy_query /= np.linalg.norm(noisy_query) + 1e-8

        hits = emb.retrieve_similar(noisy_query.tolist(), top_k=1)
        if hits:
            print(f"  Top match: '{hits[0]['id']}'  similarity={hits[0]['similarity']:.4f}")
            print(f"  Description: {hits[0]['text'][:120]}…")

    # ── 5. Save JSON results ───────────────────────────────────────────────
    json_path = str(Path(args.output_dir) / "results.json")
    result.save_json(json_path)

    print("\nDone. Open the figures in the outputs/ directory to inspect results.")


if __name__ == "__main__":
    main()

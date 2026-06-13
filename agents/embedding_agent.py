"""
EmbeddingAgent — wraps Gemini Embedding to embed cardiac CT findings.

Implements the Gemini Embedding 2 paper's concept:
  - Embeds the textual description of scan findings (text path)
  - Embeds structured feature vectors (numeric path)
  - Supports cross-modal retrieval via a simple in-memory index

In mock mode: returns deterministic pseudo-embeddings derived from features.
To use real Gemini: EmbeddingAgent(use_mock=False, api_key="YOUR_KEY")
"""

from __future__ import annotations
import hashlib
import math
import numpy as np
from typing import Optional


EMBEDDING_DIM = 3072   # Gemini Embedding 2 / gemini-embedding-001 dimension
TASK_TYPE = "RETRIEVAL_DOCUMENT"


def _mock_embed(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """
    Deterministic pseudo-embedding: hash the text to seed a unit vector.
    Same input always produces the same output — useful for reproducible demos.
    """
    seed = int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32)
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    return (vec / (np.linalg.norm(vec) + 1e-8)).tolist()


class EmbeddingAgent:
    """
    Embeds scan descriptions and features using Gemini Embedding.

    Parameters
    ----------
    use_mock : bool
        True  → deterministic pseudo-embeddings (no API key)
        False → real gemini-embedding-001 via Google AI SDK
    api_key : str | None
        Google AI API key (only needed when use_mock=False)
    output_dimensionality : int
        Matryoshka truncation dim. One of 512, 768, 1536, 3072.
        Only applied for real Gemini calls.
    """

    def __init__(
        self,
        use_mock: bool = True,
        api_key: Optional[str] = None,
        output_dimensionality: int = 768,
    ):
        self.use_mock = use_mock
        self.api_key = api_key
        self.output_dimensionality = output_dimensionality
        self._client = None
        self._index: list[dict] = []   # simple in-memory retrieval index

        if not use_mock:
            self._init_gemini()

    def _init_gemini(self) -> None:
        try:
            import google.generativeai as genai  # type: ignore
            genai.configure(api_key=self.api_key)
            self._client = genai
            print(f"[EmbeddingAgent] Using gemini-embedding-001 "
                  f"(dim={self.output_dimensionality})")
        except ImportError:
            raise ImportError(
                "google-generativeai not installed. "
                "Run: pip install google-generativeai"
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def embed_text(self, text: str) -> list[float]:
        """Embed a natural-language description of scan findings."""
        if self.use_mock:
            vec = _mock_embed(text, EMBEDDING_DIM)
            print(f"[EmbeddingAgent] Mock embedding generated  "
                  f"(dim={EMBEDDING_DIM}, truncated demo to 8D shown):")
            print(f"  [{', '.join(f'{v:.4f}' for v in vec[:8])}, ...]")
            return vec

        result = self._client.embed_content(
            model="models/gemini-embedding-001",
            content=text,
            task_type=TASK_TYPE,
            title="Cardiac CT analysis",
            output_dimensionality=self.output_dimensionality,
        )
        return result["embedding"]

    def embed_features(self, features: dict) -> list[float]:
        """
        Embed structured numeric features by converting them to a rich text
        description first (text → embedding).  This mirrors the Gemini Embedding 2
        approach of grounding multimodal inputs in a unified text space.
        """
        description = self._features_to_text(features)
        return self.embed_text(description)

    def index_scan(
        self,
        scan_id: str,
        features: dict,
        text_description: str,
        embedding: Optional[list[float]] = None,
    ) -> None:
        """Add a scan to the in-memory retrieval index."""
        if embedding is None:
            embedding = self.embed_text(text_description)
        self._index.append({
            "id": scan_id,
            "features": features,
            "text": text_description,
            "embedding": np.array(embedding, dtype=np.float32),
        })
        print(f"[EmbeddingAgent] Indexed scan '{scan_id}' "
              f"(index size: {len(self._index)})")

    def retrieve_similar(self, query_embedding: list[float], top_k: int = 3) -> list[dict]:
        """
        Cosine-similarity retrieval over the index.
        Returns top-k most similar indexed scans.
        """
        if not self._index:
            print("[EmbeddingAgent] Index is empty — nothing to retrieve.")
            return []

        q = np.array(query_embedding, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-8

        scored = []
        for entry in self._index:
            v = entry["embedding"]
            v = v / (np.linalg.norm(v) + 1e-8)
            sim = float(np.dot(q, v))
            scored.append({**entry, "similarity": sim, "embedding": None})

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:top_k]

    def embedding_summary(self, embedding: list[float]) -> dict:
        """
        Return summary statistics of an embedding vector.
        Useful for verifying the embedding without printing 3072 values.
        """
        vec = np.array(embedding, dtype=np.float32)
        return {
            "dim": len(embedding),
            "norm": round(float(np.linalg.norm(vec)), 6),
            "mean": round(float(np.mean(vec)), 6),
            "std": round(float(np.std(vec)), 6),
            "min": round(float(np.min(vec)), 6),
            "max": round(float(np.max(vec)), 6),
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _features_to_text(features: dict) -> str:
        """
        Convert structured numeric features into a rich natural-language
        description suitable for embedding.
        """
        ctr = features.get("ctr", 0)
        ctr_label = "normal" if (ctr or 0) < 0.5 else "elevated (possible cardiomegaly)"
        hu_mean = features.get("hu_mean")
        hu_std = features.get("hu_std")
        hu_str = f"{hu_mean:.1f} ± {hu_std:.1f} HU" if hu_mean is not None else "unknown"

        return (
            f"Cardiac CT scan analysis findings: "
            f"Estimated myocardial/blood-pool area {features.get('area_cm2', 0):.2f} cm². "
            f"Cardiothoracic ratio {ctr:.3f} ({ctr_label}). "
            f"Cardiac transverse width {features.get('cardiac_width_mm', 0):.1f} mm, "
            f"thoracic width {features.get('thoracic_width_mm', 0):.1f} mm. "
            f"Mean HU in cardiac region: {hu_str}. "
            f"Median HU: {features.get('hu_p50')} HU. "
            f"Voxel count in region: {features.get('voxel_count', 0)}."
        )

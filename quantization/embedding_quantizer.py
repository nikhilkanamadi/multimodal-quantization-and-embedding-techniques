"""
EmbeddingQuantizer — post-hoc quantization of dense float32 embeddings.

Implements three levels from the Gemini Embedding 2 paper's compression axis:

  Level 0 — float32 baseline         (3072D × 4 bytes = 12 288 B)
  Level 1 — Matryoshka truncation     (truncate to 768D  = 3 072 B, −75%)
  Level 2 — int8 scalar quantization  (768D  × 1 byte   =   768 B, −94%)
  Level 3 — binary quantization       (768D  / 8        =    96 B, −99%)

Each level trades recall for storage / retrieval speed.
The class also measures recall@k degradation across levels.
"""

from __future__ import annotations
import numpy as np
from typing import Optional


class EmbeddingQuantizer:
    """
    Quantize float32 embeddings at multiple compression levels
    and benchmark recall degradation.

    Parameters
    ----------
    matryoshka_dim : int
        Truncation dimension for Matryoshka compression.
        Must be ≤ original embedding dim. Gemini supports 512/768/1536/3072.
    """

    LEVELS = ["float32", "matryoshka", "int8", "binary"]

    def __init__(self, matryoshka_dim: int = 768):
        self.matryoshka_dim = matryoshka_dim

    # ── Quantization methods ──────────────────────────────────────────────

    def to_float32(self, vec: list[float]) -> np.ndarray:
        """Baseline: unit-normalised float32."""
        v = np.array(vec, dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-8)

    def to_matryoshka(self, vec: list[float]) -> np.ndarray:
        """
        Matryoshka truncation: keep only the first `matryoshka_dim` dimensions
        and re-normalise.  Lower dimensions encode coarse-grained meaning;
        higher dimensions refine it — so truncation degrades gracefully.
        """
        v = np.array(vec, dtype=np.float32)[: self.matryoshka_dim]
        return v / (np.linalg.norm(v) + 1e-8)

    def to_int8(self, vec: list[float]) -> np.ndarray:
        """
        Scalar int8 quantization after Matryoshka truncation.
        Maps the float range [min, max] → [−128, 127].
        """
        v = self.to_matryoshka(vec)
        v_min, v_max = v.min(), v.max()
        scale = (v_max - v_min) / 255.0 + 1e-8
        return np.round((v - v_min) / scale - 128).astype(np.int8)

    def to_binary(self, vec: list[float]) -> np.ndarray:
        """
        1-bit binary quantization: sign(v) → packed uint8 bitarray.
        Similarity computed via Hamming distance (popcount XOR).
        Storage: matryoshka_dim / 8 bytes.
        """
        v = self.to_matryoshka(vec)
        bits = (v > 0).astype(np.uint8)
        # Pack 8 bits per byte
        n_bytes = (len(bits) + 7) // 8
        packed = np.packbits(bits)[:n_bytes]
        return packed

    def quantize_all(self, vec: list[float]) -> dict:
        """
        Return all four representations + their storage sizes.
        """
        f32 = self.to_float32(vec)
        mat = self.to_matryoshka(vec)
        i8  = self.to_int8(vec)
        bin_ = self.to_binary(vec)

        return {
            "float32":    {"vector": f32,  "bytes": f32.nbytes,  "dim": len(f32)},
            "matryoshka": {"vector": mat,  "bytes": mat.nbytes,  "dim": len(mat)},
            "int8":       {"vector": i8,   "bytes": i8.nbytes,   "dim": len(i8)},
            "binary":     {"vector": bin_, "bytes": bin_.nbytes,
                           "dim": self.matryoshka_dim},
        }

    # ── Similarity functions ──────────────────────────────────────────────

    @staticmethod
    def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    @staticmethod
    def int8_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
        af = a.astype(np.float32)
        bf = b.astype(np.float32)
        return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-8))

    @staticmethod
    def hamming_sim(a: np.ndarray, b: np.ndarray) -> float:
        """Hamming similarity: 1 − hamming_distance / n_bits."""
        xor = np.bitwise_xor(a, b)
        differing = int(np.unpackbits(xor).sum())
        n_bits = len(a) * 8
        return 1.0 - differing / n_bits

    # ── Recall benchmark ─────────────────────────────────────────────────

    def benchmark_recall(
        self,
        query: list[float],
        corpus: list[list[float]],
        k: int = 1,
    ) -> dict:
        """
        For a query and corpus of float32 embeddings, compute recall@k
        for each quantization level vs. the float32 ground-truth ranking.

        Returns a dict with recall@k and storage stats per level.
        """
        q_f32 = self.to_float32(query)
        q_mat = self.to_matryoshka(query)
        q_i8  = self.to_int8(query)
        q_bin = self.to_binary(query)

        # Ground-truth ranking (float32)
        f32_scores = [
            self.cosine_sim(q_f32, self.to_float32(c)) for c in corpus
        ]
        gt_top_k = set(np.argsort(f32_scores)[::-1][:k])

        def recall_at_k(scores, top_k_set):
            ranked = set(np.argsort(scores)[::-1][:k])
            return len(ranked & top_k_set) / len(top_k_set)

        mat_scores = [self.cosine_sim(q_mat, self.to_matryoshka(c)) for c in corpus]
        i8_scores  = [self.int8_cosine_sim(q_i8, self.to_int8(c)) for c in corpus]
        bin_scores = [self.hamming_sim(q_bin, self.to_binary(c)) for c in corpus]

        orig_bytes = len(corpus[0]) * 4  # float32

        return {
            "float32":    {"recall@k": 1.0,
                           "bytes_per_vec": orig_bytes,
                           "compression": "1×"},
            "matryoshka": {"recall@k": round(recall_at_k(mat_scores, gt_top_k), 4),
                           "bytes_per_vec": self.matryoshka_dim * 4,
                           "compression": f"{orig_bytes / (self.matryoshka_dim * 4):.1f}×"},
            "int8":       {"recall@k": round(recall_at_k(i8_scores, gt_top_k), 4),
                           "bytes_per_vec": self.matryoshka_dim,
                           "compression": f"{orig_bytes / self.matryoshka_dim:.1f}×"},
            "binary":     {"recall@k": round(recall_at_k(bin_scores, gt_top_k), 4),
                           "bytes_per_vec": self.matryoshka_dim // 8,
                           "compression": f"{orig_bytes / (self.matryoshka_dim // 8):.1f}×"},
        }

    def print_report(self, quantized: dict, recall: Optional[dict] = None) -> None:
        print("\n=== Embedding Quantization Report ===")
        header = f"  {'Level':<14} {'Dim':>6}  {'Bytes':>6}  {'Compression':>12}"
        if recall:
            header += f"  {'Recall@1':>10}"
        print(header)
        print("  " + "─" * (60 if recall else 44))

        orig_bytes = quantized["float32"]["bytes"]
        for level, info in quantized.items():
            comp = f"{orig_bytes / info['bytes']:.1f}×"
            row = f"  {level:<14} {info['dim']:>6}  {info['bytes']:>6}  {comp:>12}"
            if recall and level in recall:
                row += f"  {recall[level]['recall@k']:>10.4f}"
            print(row)
        print()

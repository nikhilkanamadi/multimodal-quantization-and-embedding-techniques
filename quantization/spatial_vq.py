"""
SpatialVectorQuantizer — discrete codebook quantization of CT spatial features.

Inspired by VQ-VAE / VQGAN: maps continuous feature vectors extracted by
SpatialClaw's geometry primitives into a finite set of learned codewords.

In the context of the two papers:
  - SpatialClaw extracts continuous spatial measurements (area, CTR, HU stats …)
  - Gemini Embedding 2 embeds those in a unified space
  - SpatialVQ sits between them: discretises the geometry into tokens
    analogous to how VQGAN discretises visual patches into a codebook

Use cases:
  - Efficient indexing: map any scan to a small integer token
  - Retrieval: find scans with the same spatial token (approximate NN)
  - Clustering: discover natural groupings (normal vs. enlarged heart, etc.)
"""

from __future__ import annotations
import numpy as np
from typing import Optional


# Canonical feature keys extracted by the SpatialClaw-style kernel
FEATURE_KEYS = [
    "area_cm2",
    "ctr",
    "cardiac_width_mm",
    "thoracic_width_mm",
    "hu_mean",
    "hu_std",
    "hu_p50",
]

# Clinical reference ranges for z-score normalisation
# (mean, std) estimated from population norms — adjust for your dataset
_FEATURE_STATS = {
    "area_cm2":           (55.0, 20.0),
    "ctr":                (0.45, 0.07),
    "cardiac_width_mm":   (140.0, 25.0),
    "thoracic_width_mm":  (280.0, 30.0),
    "hu_mean":            (50.0,  30.0),
    "hu_std":             (80.0,  40.0),
    "hu_p50":             (45.0,  25.0),
}


def features_to_vector(features: dict) -> np.ndarray:
    """Convert a feature dict to a normalised float32 vector."""
    raw = np.array(
        [features.get(k, 0.0) or 0.0 for k in FEATURE_KEYS],
        dtype=np.float32,
    )
    # z-score normalise per feature
    normalised = np.array(
        [(raw[i] - _FEATURE_STATS[k][0]) / (_FEATURE_STATS[k][1] + 1e-8)
         for i, k in enumerate(FEATURE_KEYS)],
        dtype=np.float32,
    )
    return normalised


class SpatialVectorQuantizer:
    """
    k-means vector quantizer over CT spatial feature vectors.

    Training: fit on a corpus of feature dicts to learn K codewords.
    Inference: map any new feature dict to its nearest codeword index.

    Parameters
    ----------
    n_codes : int
        Codebook size K (number of discrete spatial tokens).
        Small K (4–16) clusters coarse cardiac phenotypes;
        large K (64–256) gives finer-grained tokens.
    n_iters : int
        k-means iterations.
    seed : int
        RNG seed for reproducible initialisation.
    """

    def __init__(self, n_codes: int = 8, n_iters: int = 50, seed: int = 42):
        self.n_codes = n_codes
        self.n_iters = n_iters
        self.seed = seed
        self.codebook: Optional[np.ndarray] = None   # shape (K, D)
        self._is_fitted = False

    # ── Training ──────────────────────────────────────────────────────────

    def fit(self, feature_dicts: list[dict]) -> "SpatialVectorQuantizer":
        """
        Learn a codebook from a list of feature dicts using k-means.
        Falls back to random codewords if corpus is smaller than n_codes.
        """
        vectors = np.stack([features_to_vector(f) for f in feature_dicts])
        n, d = vectors.shape
        k = min(self.n_codes, n)

        rng = np.random.default_rng(self.seed)

        # k-means++ initialisation
        idx = rng.integers(0, n)
        centers = [vectors[idx]]
        for _ in range(k - 1):
            dists = np.min(
                np.stack([np.sum((vectors - c) ** 2, axis=1) for c in centers]),
                axis=0,
            )
            probs = dists / (dists.sum() + 1e-12)
            centers.append(vectors[rng.choice(n, p=probs)])
        self.codebook = np.stack(centers).astype(np.float32)

        # Lloyd iterations
        for _ in range(self.n_iters):
            assignments = self._assign(vectors)
            new_centers = np.stack([
                vectors[assignments == c].mean(axis=0)
                if (assignments == c).any()
                else self.codebook[c]
                for c in range(k)
            ])
            if np.allclose(new_centers, self.codebook, atol=1e-6):
                break
            self.codebook = new_centers.astype(np.float32)

        self._is_fitted = True
        return self

    def fit_synthetic(self, n_samples: int = 64) -> "SpatialVectorQuantizer":
        """
        Fit on synthetically generated cardiac CT features.
        Useful for demo when no real corpus is available.
        Samples are drawn from the clinical reference distributions.
        """
        rng = np.random.default_rng(self.seed)
        samples = []
        for _ in range(n_samples):
            f = {k: float(rng.normal(_FEATURE_STATS[k][0], _FEATURE_STATS[k][1]))
                 for k in FEATURE_KEYS}
            # Keep CTR in realistic range
            f["ctr"] = float(np.clip(f["ctr"], 0.3, 0.8))
            samples.append(f)
        return self.fit(samples)

    # ── Inference ─────────────────────────────────────────────────────────

    def encode(self, features: dict) -> int:
        """Map a feature dict to its nearest codebook index (spatial token)."""
        self._check_fitted()
        v = features_to_vector(features)
        return int(self._assign(v[None])[0])

    def decode(self, code_idx: int) -> np.ndarray:
        """Return the codeword vector for a given index."""
        self._check_fitted()
        return self.codebook[code_idx].copy()

    def quantize(self, features: dict) -> dict:
        """
        Full VQ step: encode to index, reconstruct from codebook,
        compute quantization error.

        Returns
        -------
        dict with keys: code_idx, codeword, original_vec,
                        reconstruction_error, commitment_loss
        """
        self._check_fitted()
        v = features_to_vector(features)
        idx = int(self._assign(v[None])[0])
        codeword = self.codebook[idx]
        error = float(np.linalg.norm(v - codeword))
        commitment = float(np.sum((v - codeword) ** 2))
        return {
            "code_idx":           idx,
            "codeword":           codeword.tolist(),
            "original_vec":       v.tolist(),
            "reconstruction_error": round(error, 5),
            "commitment_loss":    round(commitment, 5),
            "phenotype_label":    self._phenotype_label(idx, codeword),
        }

    def batch_encode(self, feature_list: list[dict]) -> np.ndarray:
        """Encode a list of feature dicts → array of code indices."""
        self._check_fitted()
        vecs = np.stack([features_to_vector(f) for f in feature_list])
        return self._assign(vecs)

    # ── Analysis ──────────────────────────────────────────────────────────

    def codebook_summary(self) -> list[dict]:
        """
        Describe each codeword in clinical terms by denormalising back
        to original feature units.
        """
        self._check_fitted()
        summary = []
        for i, cw in enumerate(self.codebook):
            denorm = {
                k: round(float(cw[j]) * _FEATURE_STATS[k][1] + _FEATURE_STATS[k][0], 2)
                for j, k in enumerate(FEATURE_KEYS)
            }
            summary.append({
                "code_idx": i,
                "phenotype": self._phenotype_label(i, cw),
                **denorm,
            })
        return summary

    def print_codebook(self) -> None:
        print("\n=== Spatial VQ Codebook ===")
        print(f"  K={self.n_codes} codewords  |  D={len(FEATURE_KEYS)} features")
        print(f"  {'Code':>4}  {'Phenotype':<28}  {'CTR':>6}  {'Area cm²':>9}  {'HU p50':>7}  {'Error':>8}")
        print("  " + "─" * 72)
        for row in self.codebook_summary():
            print(f"  {row['code_idx']:>4}  {row['phenotype']:<28}  "
                  f"{row['ctr']:>6.3f}  {row['area_cm2']:>9.2f}  "
                  f"{row['hu_p50']:>7.1f}")
        print()

    def print_quantization_result(self, result: dict) -> None:
        print("\n=== Spatial VQ Result ===")
        print(f"  Code index           : {result['code_idx']}")
        print(f"  Phenotype            : {result['phenotype_label']}")
        print(f"  Reconstruction error : {result['reconstruction_error']}")
        print(f"  Commitment loss      : {result['commitment_loss']}")
        print(f"  Original vector      : {[round(x, 4) for x in result['original_vec']]}")
        print(f"  Codeword             : {[round(x, 4) for x in result['codeword']]}")

    # ── Helpers ───────────────────────────────────────────────────────────

    def _assign(self, vectors: np.ndarray) -> np.ndarray:
        """Return nearest codeword index for each row in vectors."""
        diffs = vectors[:, None, :] - self.codebook[None, :, :]  # (N, K, D)
        dists = np.sum(diffs ** 2, axis=-1)                       # (N, K)
        return np.argmin(dists, axis=-1)

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Call fit() or fit_synthetic() before encoding.")

    @staticmethod
    def _phenotype_label(idx: int, codeword: np.ndarray) -> str:
        """
        Heuristic clinical label from the codeword's CTR dimension (index 1).
        CTR is the most clinically interpretable axis.
        """
        ctr_z = float(codeword[1])     # z-scored; mean=0.45, std=0.07
        ctr   = ctr_z * 0.07 + 0.45   # denormalise

        hu_z  = float(codeword[4])     # hu_mean z-score
        hu    = hu_z * 30.0 + 50.0    # denormalise

        size  = float(codeword[0])     # area_cm2 z-score

        if ctr >= 0.60:
            base = "Cardiomegaly"
        elif ctr >= 0.50:
            base = "Borderline cardiac size"
        else:
            base = "Normal cardiac size"

        density = "dense" if hu > 80 else "low-density"
        volume  = "large" if size > 1.0 else ("small" if size < -1.0 else "medium")

        return f"{base} / {volume} / {density}"

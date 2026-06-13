# Cardiac CT Spatial Reasoning with Multimodal Embedding & Quantization

A demonstration system that combines two 2025 research papers into a working pipeline applied to cardiac CT (DICOM) images — featuring agentic spatial reasoning, multimodal embedding, and multi-level quantization.

---

## Reference Papers

| # | Paper | arXiv | Core Contribution |
|---|---|---|---|
| 1 | **Gemini Embedding 2: A Native Multimodal Embedding Model from Gemini** | [2605.27295](https://arxiv.org/abs/2605.27295) | Unified video/audio/image/text embedding in a single 3072-dim space with Matryoshka support |
| 2 | **SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning** | [2606.13673](https://arxiv.org/abs/2606.13673) | Training-free agent that writes and executes Python code iteratively against a stateful kernel with geometry primitives |

---

## What This System Demonstrates

The two papers operate at **different layers of the same problem**: one handles *representation* (what does this scan mean?), the other handles *reasoning* (where is structure X and how does it relate to Y?). This project combines them into a single cardiac imaging pipeline and adds a quantization layer that compresses the resulting embeddings for real-world storage and retrieval.

```
User task (natural language)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│              VLM Agent  (SpatialClaw — Paper 2)           │
│   Writes executable Python code steps iteratively         │
│   Observes intermediate results before next step          │
└────────────────────────┬──────────────────────────────────┘
                         │ code strings
                         ▼
┌───────────────────────────────────────────────────────────┐
│              Stateful Python Kernel                       │
│   Pre-loaded imaging & geometry primitives                │
│   Variables persist across steps (SpatialClaw design)     │
│                                                           │
│   Imaging primitives:                                     │
│     load_dicom · get_pixel_array · apply_cardiac_window   │
│     get_pixel_spacing · dicom_metadata_summary            │
│                                                           │
│   Geometry primitives:                                    │
│     threshold_segment · morphological_clean               │
│     find_contours_in_mask · largest_contour               │
│     measure_area_cm2 · find_centroid · bounding_box       │
│     measure_distance_mm · cardiothoracic_ratio            │
│     get_hu_statistics · estimate_thoracic_width           │
└────────────────────────┬──────────────────────────────────┘
                         │ spatial measurements + figures
                         ▼
┌───────────────────────────────────────────────────────────┐
│         Embedding Agent  (Gemini Embedding 2 — Paper 1)   │
│   Converts measurement text to 3072-dim float32 vector    │
│   Supports Matryoshka truncation (512/768/1536/3072)      │
│   Indexes scan for cross-modal retrieval                  │
└────────────────────────┬──────────────────────────────────┘
                         │ dense float32 embedding
                         ▼
┌───────────────────────────────────────────────────────────┐
│              Quantization Layer  (this project)           │
│                                                           │
│   EmbeddingQuantizer:                                     │
│     float32 → Matryoshka → int8 → binary (128× smaller)  │
│                                                           │
│   SpatialVectorQuantizer:                                 │
│     geometry features → k-means codebook → discrete token │
│     maps scan to one of K phenotype codewords            │
└───────────────────────────────────────────────────────────┘
```

---

## Paper-to-Code Mapping

### Paper 1 — Gemini Embedding 2 (`arxiv:2605.27295`)

| Paper Concept | Where It Appears in This Project |
|---|---|
| Native multimodal encoder (image + text + video + audio) | `agents/embedding_agent.py` — `EmbeddingAgent` wraps `gemini-embedding-001` (or mock); text description of CT findings is the modality bridge |
| Unified representation space | All scan embeddings land in the same 3072-dim space, enabling cross-modal retrieval |
| Matryoshka Representation Learning (MRL) | `quantization/embedding_quantizer.py` — `to_matryoshka(dim=768)` truncates and re-normalises |
| Task-type conditioning (`RETRIEVAL_DOCUMENT`) | `agents/embedding_agent.py` — `TASK_TYPE = "RETRIEVAL_DOCUMENT"` passed to the API |
| Zero-shot domain generalisation | Demo uses a generic pydicom test CT, not a cardiac-specific training set |
| Cross-modal retrieval | `EmbeddingAgent.retrieve_similar()` — cosine similarity over the indexed embedding store |
| Binary / int8 quantization (mentioned in related work) | `EmbeddingQuantizer.to_int8()`, `to_binary()` with Hamming similarity |

### Paper 2 — SpatialClaw (`arxiv:2606.13673`)

| Paper Concept | Where It Appears in This Project |
|---|---|
| Executable Python code as the action interface | `agents/vlm_agent.py` — VLM generates Python code strings, not rigid tool calls |
| Stateful kernel with pre-loaded primitives | `kernel/stateful_kernel.py` — `StatefulKernel` with persistent `_ns` namespace |
| Iterative observation → next step | `orchestrator.py` — each `Observation` object fed back to VLM before the next code step |
| Perception primitives | `kernel/imaging_primitives.py` — DICOM loading, HU conversion, CT windowing |
| Geometry primitives | `kernel/geometry_primitives.py` — segmentation, contours, spatial measurement |
| Training-free across VLMs | `VLMAgent(use_mock=True/False)` — swap any VLM without retraining; mock shows the pattern |
| 3D/4D spatial reasoning | `load_dicom_series()` + `get_slice_at()` ready for multi-slice CT volumes |
| +11.2 point improvement over rigid tool-calling | Code-as-interface allows the agent to compose primitives adaptively per step |

---

## System Architecture & File Structure

```
Quantization/
│
├── main.py                          ← Entry point. Runs the full pipeline.
│
├── orchestrator.py                  ← SpatialReasoningOrchestrator
│                                       Drives the VLM↔Kernel loop
│                                       Calls Embedding + Quantization phases
│
├── kernel/
│   ├── imaging_primitives.py        ← DICOM I/O, HU conversion, windowing
│   ├── geometry_primitives.py       ← Segmentation, contours, measurements
│   └── stateful_kernel.py          ← Persistent Python execution namespace
│
├── agents/
│   ├── vlm_agent.py                 ← Code-generating VLM (mock + Gemini stub)
│   └── embedding_agent.py          ← Embedding agent (mock + gemini-embedding-001)
│
├── quantization/
│   ├── embedding_quantizer.py       ← float32 → Matryoshka → int8 → binary
│   └── spatial_vq.py               ← k-means VQ codebook over CT geometry features
│
├── data/
│   └── fetch_sample.py             ← pydicom built-in or TCIA download
│
└── outputs/
    ├── step02_fig1.png             ← CT windowing comparison
    ├── step03_fig1.png             ← Soft-tissue segmentation overlay
    ├── step05_fig1.png             ← Annotated spatial analysis
    └── results.json                ← Full structured output
```

---

## Step-by-Step Workflow

The pipeline executes in **eight logical phases**:

### Phase 1 — DICOM Ingestion & Header Inspection (Step 1)

The kernel loads the DICOM file and extracts Hounsfield Unit values.

```
DICOM file
    │
    ├─ pydicom.dcmread()
    ├─ pixel_array × RescaleSlope + RescaleIntercept  →  HU array
    └─ PixelSpacing, SliceThickness, Modality, WindowCenter/Width
```

**Observed output from the demo run:**
```
PatientID       : 1CT1
Modality        : CT
SliceThickness  : 5.0 mm
PixelSpacing    : 0.661 mm × 0.661 mm
HU array shape  : (128, 128)
HU range        : [-896.0, 1167.0]
```

---

### Phase 2 — CT Windowing (Step 2)

Raw HU values span ~2000 units; the human eye perceives ~256. Windowing maps the clinically relevant range to [0, 255].

```
Cardiac soft-tissue window: WC = 40 HU,  WW = 400 HU
  → clips to [-160, 240] HU  →  normalises to uint8 [0, 255]

Lung window   : WC = -600, WW = 1500
Bone window   : WC =  400, WW = 1800
```

**Output figure:** [outputs/step02_fig1.png](outputs/step02_fig1.png)

Left panel shows raw HU values; right panel shows the cardiac-windowed image that isolates soft-tissue contrast.

---

### Phase 3 — Soft-Tissue Segmentation (Step 3)

The agent segments the cardiac candidate region using HU thresholding and morphological operations.

```
threshold_segment(hu, low=-150, high=250)   →  binary mask
morphological_clean(open=2, close=4, k=7)   →  noise removal + hole filling
central_crop(15%–85%)                        →  exclude chest wall
find_contours_in_mask()                      →  OpenCV external contours
largest_contour()                            →  keep dominant region
```

**Observed output:**
```
Contours found   : 1
Largest area     : 5974 px
```

**Output figure:** [outputs/step03_fig1.png](outputs/step03_fig1.png)

Red outline shows the detected soft-tissue boundary overlaid on the windowed CT.

---

### Phase 4 — Spatial Measurements (Step 4)

All geometry primitives run inside the stateful kernel, accumulating measurements in a shared namespace.

```
cardiac_mask (filled contour)
    ├─ measure_area_cm2()        →  26.14 cm²
    ├─ find_centroid()           →  (72.0, 63.4) px
    ├─ bounding_box()            →  [row 19–107, col 19–107]
    ├─ cardiac_width_mm          →  58.2 mm
    │
    └─ body_mask (HU > -200)
           └─ estimate_thoracic_width()  →  84.0 mm

cardiothoracic_ratio(58.2, 84.0)  =  0.693  ←  ELEVATED (≥0.50)
```

**HU Statistics inside cardiac region:**

| Statistic | Value |
|---|---|
| Mean | 96.51 HU |
| Std | 197.6 HU |
| p5 | -74.0 HU |
| Median (p50) | 33.0 HU |
| p95 | 579.0 HU |
| Voxels in region | 6,145 |

> **Note:** The wide HU std (197.6) reflects the heterogeneity of the pydicom test slice (muscle, fat, and bone tissue all present). A true cardiac CT with contrast would show a tighter distribution around 60–80 HU for myocardium and 200–400 HU for contrast-enhanced blood pool.

---

### Phase 5 — Annotated Visualisation (Step 5)

The agent composes a final annotated figure with all spatial findings overlaid.

**Output figure:** [outputs/step05_fig1.png](outputs/step05_fig1.png)

```
Red outline   →  cardiac contour
Green dot     →  centroid at (72, 63)
Blue box      →  bounding box [19:107, 19:107]
Title         →  Area: 26.14 cm²  |  CTR: 0.693 (Elevated)
```

---

### Phase 6 — Feature Vector Construction (Step 6)

The kernel builds a normalised feature vector from all measurements — the bridge between SpatialClaw's geometry output and the Gemini Embedding input.

```
keys = [area_cm2, ctr, cardiac_width_mm, thoracic_width_mm,
        hu_mean, hu_std, hu_p50]

raw_vec  = [26.14, 0.693, 58.21, 84.01, 96.51, 197.6, 33.0]
norm_vec = [0.1062, 0.0028, 0.2365, 0.3413, 0.3921, 0.8028, 0.1341]

text_description:
  "Cardiac CT scan. Estimated cardiac area 26.14 cm².
   Cardiothoracic ratio 0.693 (elevated, possible cardiomegaly).
   Mean myocardial HU 96.51 ± 197.6.
   Cardiac width 58.2 mm, thoracic width 84.0 mm."
```

---

### Phase 7 — Embedding (Gemini Embedding 2 Layer)

The text description is embedded using the Gemini Embedding architecture into a 3072-dimensional unified representation space.

```
text_description  →  gemini-embedding-001 (or mock)
                  →  float32[3072], unit-normalised

Embedding stats:
  dim  : 3072
  norm : 1.0  (unit sphere)
  mean : 0.000248
  std  : 0.01804
  min  : -0.057931
  max  :  0.062022
```

The resulting vector is indexed in the in-memory retrieval store, enabling future cross-modal queries.

---

### Phase 8 — Quantization

This phase compresses the embedding at multiple levels and maps the geometry features to a discrete spatial token.

#### 8a. Embedding Quantization

| Level | Mechanism | Dim | Bytes | Compression | Use Case |
|---|---|---|---|---|---|
| `float32` | Baseline unit-normalised | 3072 | 12,288 | 1× | Full precision retrieval |
| `matryoshka` | Truncate first 768 dims + re-normalise | 768 | 3,072 | **4×** | Fast approximate retrieval |
| `int8` | Map [min, max] → [-128, 127] | 768 | 768 | **16×** | On-device / edge storage |
| `binary` | sign(v) packed as bits | 768 | 96 | **128×** | Billion-scale index (Hamming) |

The Matryoshka design from Paper 1 means that the first 768 dimensions already encode the coarsest-grained semantics — truncation loses detail but not structure, so recall degrades gracefully rather than catastrophically.

#### 8b. Spatial Vector Quantization

A k-means codebook (`K=8`) is learned over the geometry feature space and maps each scan to one of 8 discrete **spatial phenotype tokens**.

```
Feature vector (7D, z-scored):
  [-1.443, 3.471, -3.272, -6.533, 1.550, 2.940, -0.480]

Nearest codeword  →  Code index 2
Phenotype label   →  "Normal cardiac size / medium / low-density"
Reconstruction error : 8.089  (distance from centroid of that cluster)
Commitment loss      : 65.42
```

The codebook functions analogously to VQ-VAE / VQGAN codebooks: instead of discretising visual patches, it discretises clinical cardiac phenotypes.

---

## Actual Results from Demo Run

| Metric | Value |
|---|---|
| DICOM source | pydicom built-in `CT_small.dcm` (128×128, 0.661 mm spacing) |
| Cardiac region area | **26.14 cm²** |
| Cardiothoracic ratio | **0.693** — *Elevated* (normal < 0.50) |
| Cardiac transverse width | 58.2 mm |
| Thoracic transverse width | 84.0 mm |
| Centroid | (72.0, 63.4) pixels |
| Mean HU (region) | 96.51 ± 197.6 |
| Embedding dim | 3072 (float32) |
| Compressed embedding | 96 bytes (binary, 128× smaller) |
| Spatial VQ token | Code 2 — "Normal cardiac size / medium / low-density" |
| Pipeline elapsed | **0.26 s** (mock mode) |
| Steps executed | 6 |
| Figures saved | 3 |

---

## Setup and Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run in mock mode (no API key required)

```bash
python main.py
```

### Run with real Gemini API

```bash
python main.py --api-key YOUR_GEMINI_API_KEY
```

### Use your own DICOM file

```bash
python main.py --dicom /path/to/your/cardiac_ct.dcm
```

### Download a richer TCIA sample first

```bash
python main.py --download
```

### Options

```
--api-key     Gemini API key (enables real VLM + Embedding)
--dicom       Path to a local DICOM file
--download    Download a TCIA public cardiac CT sample
--output-dir  Directory for figures and results.json (default: outputs/)
--max-steps   Cap on VLM reasoning steps (default: 6)
```

---

## Architecture Decisions

### Why Python code as the action interface (SpatialClaw)?

Traditional tool-calling passes a fixed schema to the LLM and enforces a rigid call structure. SpatialClaw's insight is that medical spatial reasoning is *compositional* — a good analysis of a CT slice requires conditionally combining different primitives depending on what the image looks like. By letting the VLM write code, the agent can:

- Use results of one operation to parameterise the next (e.g., use the centroid found in step 3 to crop the region analysed in step 4)
- Handle edge cases inline (e.g., guard for empty contours)
- Compose loops, conditionals, and array operations that no fixed tool schema can express

### Why Matryoshka for embedding compression?

Standard truncation of a dense embedding (e.g., taking the first 768 of 3072 dims) destroys meaning because the dimensions are not ordered by importance. Matryoshka training explicitly teaches the model that earlier dimensions must be sufficient for coarser-grained matching, so truncation is a principled compression — not destructive lossy sampling. The result is that a 768-dim Matryoshka vector is meaningfully comparable to other 768-dim Matryoshka vectors, whereas a naively truncated float32 embedding is not.

### Why Spatial VQ (k-means codebook)?

The geometry outputs from SpatialClaw are continuous: a CTR of 0.51 and 0.52 are different numbers but clinically identical. A codebook collapses this continuous space into discrete, clinically interpretable clusters. This enables:

- **Coarse retrieval by token** — find all "cardiomegaly / large volume" scans in O(1) bucket lookup
- **Anomaly detection** — a scan with high reconstruction error is an outlier from all learned phenotypes
- **Compression** — 8 codewords = 3 bits per scan vs. 7×32 = 224 bits for the raw feature vector

---

## What This System Can Solve Right Now

| Task | How |
|---|---|
| Cardiac region localisation | Thresholding + contour detection in the stateful kernel |
| Cardiothoracic ratio measurement | `cardiothoracic_ratio(cardiac_w, thoracic_w)` primitive |
| Cardiomegaly screening | CTR ≥ 0.50 flag raised automatically in step 4 |
| HU tissue characterisation | `get_hu_statistics()` inside segmented mask |
| Scan embedding for retrieval | `gemini-embedding-001` (or mock) → indexed for cosine similarity |
| Compressed embedding storage | 12 288 bytes → 96 bytes (128× via binary quantization) |
| Discrete phenotype classification | SpatialVQ assigns a clinical token (e.g., "Borderline cardiac size / large / dense") |
| Multi-slice CT volumes | `load_dicom_series()` + `get_slice_at()` already wired in the kernel |
| Cross-modal retrieval | Query by text → retrieve similar scans by embedding cosine similarity |

---

## What This System Can Evolve to Solve

### Near-term (plug in real API key + real DICOM corpus)

| Capability | What to Add |
|---|---|
| **Real cardiac CT analysis** | Provide actual cardiac DICOM (TCIA `ACRIN-NSCLC-FDG-PET` or similar); refine HU thresholds to 20–80 HU for true myocardium |
| **Full Gemini VLM reasoning** | Set `VLMAgent(use_mock=False, api_key=...)` — the VLM observes the actual CT figure at each step and adapts code generation |
| **Real Gemini Embedding 2** | Set `EmbeddingAgent(use_mock=False)` — 3072-dim vectors that understand cross-modal semantics natively |
| **Recall@k benchmarking** | `EmbeddingQuantizer.benchmark_recall(query, corpus, k=10)` — measure how much recall each compression level loses |
| **Multi-slice 3D reasoning** | Extend mock VLM steps to iterate `get_slice_at(volume, i)` across all slices; track structures in 3D |

### Medium-term (research extensions)

| Direction | Mechanism |
|---|---|
| **Cardiac chamber segmentation** | Replace broad HU threshold with a fine-grained multi-class mask (left ventricle, right ventricle, atria) using a U-Net embedded as a kernel primitive |
| **4D motion tracking** | Load ECG-gated DICOM series; SpatialClaw iterates across cardiac phases to compute ejection fraction |
| **Cross-modal retrieval at scale** | Replace the in-memory index with FAISS IVF-PQ; int8-quantized Gemini Embedding 2 vectors support billion-scale ANN search |
| **Report generation** | After the spatial reasoning loop, feed all observations + figures to Gemini Vision to auto-generate a structured radiology report |
| **Anomaly detection** | Scans with high Spatial VQ reconstruction error (outliers from the codebook) can be automatically flagged for radiologist review |
| **Population phenotyping** | Fit the SpatialVQ codebook on a large DICOM corpus; the resulting K codewords reveal natural phenotype clusters without supervision |

### Long-term (full system vision)

```
Incoming CT scan (DICOM)
        │
        ▼
SpatialClaw agent  →  iterative geometry analysis  →  measurements
        │
        ▼
Gemini Embedding 2  →  3072-dim unified space
        │
        ├──► int8 index  →  coarse population-level retrieval
        ├──► binary index  →  billion-scale Hamming search
        └──► SpatialVQ token  →  instant phenotype bucket lookup
                │
                ▼
        Similar case retrieval
        Outcome prediction from matched cohort
        Auto-generated radiology report
        Anomaly flag if reconstruction error > threshold
```

The long-term vision is a **multimodal cardiac intelligence system** where:
- Every scan is embedded once and stored in compressed form
- Any clinical question ("find cases similar to this cardiomegaly pattern") is answered by embedding the question and retrieving by similarity
- The SpatialClaw agent can be re-run on demand to answer new spatial queries without retraining
- The quantization layer keeps storage and retrieval latency practical at population scale

---

## Limitations of the Current Demo

| Limitation | Reason | Fix |
|---|---|---|
| Test image is not cardiac | pydicom's `CT_small.dcm` is a generic 128×128 CT slice | Use a real cardiac DICOM (TCIA download or own data) |
| VLM reasoning is pre-scripted | No API key in demo mode | Add `--api-key` to get true adaptive reasoning |
| Embeddings are deterministic mock | Hash-based pseudo-vectors, not semantic | Add `--api-key` to get real Gemini Embedding |
| Spatial VQ trained on synthetic data | k-means fit on sampled Gaussians | Fit on a real cardiac CT corpus for meaningful codewords |
| Single 2D slice | `CT_small.dcm` has one slice | Use a TCIA multi-slice series for 3D/4D analysis |
| No clinical validation | Demo only | Results should not be used for clinical decisions |

---

## Dependencies

```
pydicom>=2.4.0          DICOM file I/O
numpy>=1.24.0           Array operations
opencv-python>=4.8.0    Contour detection, morphology, drawing
matplotlib>=3.7.0       Figure generation (non-interactive Agg backend)
scipy>=1.11.0           center_of_mass for centroid computation
Pillow>=10.0.0          Image I/O support
google-generativeai>=0.7.0   Real Gemini API (optional — mock works without it)
requests>=2.31.0        TCIA download
```

---

## License

This project is for educational and research demonstration purposes. The DICOM test file is included with pydicom under its open license. All other code is original. Not for clinical use.

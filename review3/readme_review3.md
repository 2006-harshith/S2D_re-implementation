# S2D-Mamba: Technical Architecture & Review 3 Benchmark Reference

This document serves as the comprehensive technical reference for the **S2D-Mamba** model evaluated on the Amrita HPC cluster for Review 3. It details the system architecture, directory layout, file-by-file module responsibilities, benchmark results, and step-by-step reproduction instructions.

---

## 1. Remote HPC Cluster Environment

* **Host Machine:** Amrita High Performance Computing Cluster (`y_rajeshwar@amritahpc.cm.cluster`)
* **Project Directory:** `/home/y_rajeshwar/S2D`
* **GPU Hardware:** 1x NVIDIA Tesla V100-PCIE-16GB (Driver: 510.47.03, CUDA: 11.6)
* **Python Environment:** Python 3.8.7 inside virtual environment (`source venv/bin/activate`)
* **Core Libraries:** PyTorch 1.13.1+cu116, Torchvision 0.14.1+cu116, Timm 0.4.12, Einops 0.6.1, OpenCV 4.9.0

---

## 2. System Architecture & Diagrammatic Explanation

### A. End-to-End Pipeline Overview
The model adapts a 12-layer Vision Transformer (ViT-Base, $D=768$) to video facial expression recognition. Layers 0 through 10 use standard S2D adapters, while Layer 11 integrates bidirectional State Space Models.

```text
========================================================================================================
                                     S2D-MAMBA END-TO-END PIPELINE
========================================================================================================

  Video Frames (B, 3, 16, 224, 224)
         │
         ├───► [MobileFaceNet Landmark Extractor] ──► Facial Landmark Tokens: A (B*16, 196, 128)
         │                                                                   │
         └───► [Patch Embedding (16x16)] ──► RGB Patch Tokens: X (B*16, 196, 768)
                                                    │                        │
                                                    ▼                        ▼
                                     ┌──────────────────────────────────────────────┐
                                     │  Layers 0 through 10: Standard S2D Blocks    │
                                     │  • ViT Self-Attention (Spatial)              │
                                     │  • TMA: Multi-Head Temporal Attention O(T^2) │
                                     │  • MCP: Local 1x1 Convolutions               │
                                     └──────────────────────┬───────────────────────┘
                                                            │
                                                            ▼
                                     ┌──────────────────────────────────────────────┐
                                     │  Layer 11: Mamba_Prompt_block (Novel SSM)    │
                                     │                                              │
                                     │  ┌────────────────────────────────────────┐  │
                                     │  │ TMAdapter_Mamba (Bidirectional 1D SSM) │  │
                                     │  │ Complexity: O(T) over T=16 frames      │  │
                                     │  └───────────────────┬────────────────────┘  │
                                     │                      ▼                       │
                                     │  ┌────────────────────────────────────────┐  │
                                     │  │ MCP_Mamba (Spatial 2D Bidirectional)   │  │
                                     │  │ Complexity: O(N) over N=196 patches    │  │
                                     │  └───────────────────┬────────────────────┘  │
                                     └──────────────────────┼───────────────────────┘
                                                            │
                                                            ▼
                                             [Temporal Pooling & Linear Head]
                                                            │
                                                            ▼
                                             7-Class Emotion Logits Output
========================================================================================================
```

---

### B. Layer 11 Module 1: TMAdapter_Mamba (Bidirectional Temporal SSM)
In the baseline, the Temporal Modeling Adapter (TMA) applies Multi-Head Self-Attention across temporal frames, which scales quadratically ($\mathcal{O}(T^2)$). In `TMAdapter_Mamba`, temporal tokens are rearranged and processed using a bidirectional 1D selective state space scan.

```text
  Token Input x: (B*T, N, D)
         │
         ▼
  Rearrange: '(b t) n d -> (b n) t d'  [Shape: (B*N, 16, 768)]
         │
         ├──► Linear Down-Projection (768 -> 192) + LayerNorm
         │           │
         │           ▼
         │    ┌────────────────────────────────────────────────────────┐
         │    │                 BiMambaBlock (1D SSM)                  │
         │    │                                                        │
         │    │   Forward Sequence (t=1..16) ──► MambaBlock (Forward)  │
         │    │                                      │                 │
         │    │   Reverse Sequence (t=16..1) ──► MambaBlock (Backward) │
         │    │                                      │                 │
         │    │   Output = 0.5 * (Forward + Flip(Backward))            │
         │    └──────────────────────┬─────────────────────────────────┘
         │                           │
         │                           ▼
         │           Linear Up-Projection (192 -> 768, Zero-Initialized)
         │                           │
         ▼                           ▼
       [+] <─────────────────────────┘  (Residual Connection)
         │
         ▼
  Rearrange back: '(b n) t d -> (b t) n d'  [Shape: (B*T, 196, 768)]
         │
         ▼
  Spatial Adapter + LayerNorm ──► Output to MCP
```

---

### C. Layer 11 Module 2: MCP_Mamba (Spatial Bidirectional SSM Prompter)
In the baseline, the Multi-view Complementary Prompter (MCP) fuses visual tokens with landmark features using local $1 \times 1$ convolutions. Because $1 \times 1$ convolutions operate on isolated coordinates, distant facial landmarks cannot interact. `MCP_Mamba` flattens the $14 \times 14 = 196$ spatial patches into a sequence and models non-local geometric dependencies in linear time $\mathcal{O}(N)$.

```text
  Visual Features x0: (B*T, 768, 14, 14)       Landmark Features x1: (B*T, 768, 14, 14)
            │                                             │
            ▼                                             ▼
  Flatten & Transpose: (B*T, 196, 768)          Flatten & Transpose: (B*T, 196, 768)
            │                                             │
            ▼                                             ▼
  LayerNorm + Down-Proj (768 -> 192)            LayerNorm + Down-Proj (768 -> 192)
            │                                             │
            └──────────────────────┬──────────────────────┘
                                   │
                                   ▼
                         Element-wise Sum (h0 + h1)
                                   │
                                   ▼
                    ┌─────────────────────────────┐
                    │  Spatial BiMambaBlock (2D)  │
                    │  Scans 196 flattened tokens │
                    │  Forward & Backward         │
                    └──────────────┬──────────────┘
                                   │
                                   ▼
                         Up-Projection (192 -> 768)
                                   │
                                   ▼
                         Reshape to (B*T, 768, 14, 14)
```

---

## 3. Project File Structure & Module Responsibilities

The following breakdown details the core files created and modified for S2D-Mamba, their exact locations, and their technical functions:

```text
/home/y_rajeshwar/S2D/
├── mamba.py                      # Core Selective State Space Model (S6) implementation
├── model_finetuning.py           # S2D & S2D-Mamba architecture definitions (TMA, MCP, Layer 11)
├── run_class_finetuning.py       # Fine-tuning training loop & parameter unfreezing logic
├── predict.py                    # Standalone multi-input emotion prediction CLI tool
├── utils/
│   └── __init__.py               # NativeScaler initialization with numerical gradient clamp
├── scripts/
│   ├── ft_dfew_mamba.sh          # S2D-Mamba fine-tuning execution script
│   ├── eval_dfew_mamba.sh        # Official multi-view test benchmark evaluation script
│   ├── progress_mamba.py         # Per-epoch training & validation progress console viewer
│   └── summary_review3.py        # 3-way head-to-head benchmark comparison table
└── review3/
    ├── plot_loss_curve.py        # Generates Epoch vs. Loss curve
    ├── plot_war_uar_curve.py     # Generates Epoch vs. WAR and UAR accuracy curves
    ├── generate_curves.py        # Unified training metrics dashboard generator
    ├── generate_heatmap.py       # Grad-CAM spatial attention heatmap visualization tool
    ├── ppt_context.md            # Slide-by-slide presentation reference & defense notes
    └── readme_review3.md         # Master technical reference document (this file)
```

### Module Descriptions:

#### 1. Core Model & Architecture Files
* **`mamba.py` (Mamba S6 Engine):**
  * Implements the standalone, pure PyTorch Selective State Space Model (`MambaBlock`) and bidirectional wrapper (`BiMambaBlock`).
  * Features Zero-Order Hold (ZOH) discretization with input-dependent $\Delta$, S4D real initialization, and vectorized tensor broadcasting for fast scan execution without string-parsed `einsum`.
  * Enforces FP32 arithmetic during continuous state recurrence under mixed precision (AMP) to prevent underflow.
* **`model_finetuning.py` (Model Architecture Definition):**
  * Houses the S2D Vision Transformer backbone.
  * Implements `TMAdapter_Mamba` (1D temporal SSM), `MCP_Mamba` (2D spatial SSM), and `Mamba_Prompt_block` (Layer 11 drop-in replacement).
  * Registers `@register_model s2d_mamba_base_patch16_224` and excludes SSM state parameters (`A_log`, `D`) from weight decay in `no_weight_decay()`.
* **`run_class_finetuning.py` (Training & Unfreezing Engine):**
  * Main training script managing epoch loops, mixed-precision loss scaling, and evaluation.
  * Configures the parameter freezing loop to specifically unfreeze adapter parameters, including `mamba` and `Mamba` named modules, while keeping base ViT weights frozen.
* **`utils/__init__.py` (Numerical Stability Helper):**
  * Configures `NativeScalerWithGradNormCount` with `GradScaler(init_scale=1024.0)` instead of default 65536.0, preventing iteration-0 gradient overflow on NVIDIA V100.

#### 2. Training, Benchmark, & Inference Scripts
* **`scripts/ft_dfew_mamba.sh`:**
  * Bash runner for S2D-Mamba fine-tuning on DFEW Split 1. Sets batch size $4 \times 2$ gradient accumulation steps (effective batch size 8), AdamW optimizer, cosine lr schedule ($1\text{e-}5$), and gradient clipping (1.0).
* **`scripts/eval_dfew_mamba.sh`:**
  * Official evaluation script executing multi-view testing (2 temporal segments $\times$ 2 spatial crops, 9,364 test runs on 2,340 clips). Saves `evaluation_summary.txt` and `predictions.csv`.
* **`scripts/progress_mamba.py`:**
  * Console utility that parses `log.txt` and prints epoch-by-epoch training loss, validation accuracy, WAR%, UAR%, and tracks best validation milestones.
* **`scripts/summary_review3.py`:**
  * Standalone script generating the 3-way head-to-head comparison table between Paper Target, Original Baseline, and S2D-Mamba.
* **`predict.py`:**
  * CLI tool for single video, frame directory, or image prediction. Auto-detects `checkpoint-best.pth`, extracts MobileFaceNet landmarks, runs S2D-Mamba inference, and outputs emotion confidence percentages and ASCII terminal bar charts.

#### 3. Review 3 Deliverables (`review3/`)
* **`review3/plot_loss_curve.py`:** Parses `log.txt` and outputs publication-quality training and validation loss curves.
* **`review3/plot_war_uar_curve.py`:** Parses `log.txt` and plots validation WAR (%) and UAR (%) across epochs against paper benchmark lines.
* **`review3/generate_curves.py`:** Combines loss and accuracy curves into a comprehensive 2-panel figure (`training_metrics_dashboard.png`).
* **`review3/generate_heatmap.py`:** Hooks into Layer 11 spatial tokens to compute Grad-CAM saliency maps across video frames, illustrating model attention over eyes, eyebrows, and mouth.
* **`review3/ppt_context.md`:** Structured slide-by-slide bullet points, HPC environment metadata, and defense justifications for presentation slides.
* **`review3/readme_review3.md`:** This master documentation file.

---

## 4. DFEW Split 1 Benchmark Results

Official evaluation using multi-segment $\times$ multi-crop testing (2 temporal segments $\times$ 2 spatial crops, 9,364 test evaluations over 2,340 clips):

### Overall Comparison
| Model Architecture | Epochs Trained | Best Val Accuracy | Test WAR (%) | Test UAR (%) | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Paper Target (README.md)** | 100 | -- | **76.16%** | **61.56%** | -- |
| **Original S2D Baseline** | 100/100 | **70.44%** *(ep 83)* | **71.37%** | **56.42%** | **0.5616** |
| **S2D-Mamba (Novel SSM)** | **100/100** | **69.50%** *(ep 71)* | **71.08%** | **56.02%** | **0.5588** |

### Per-Class Expression Accuracies (DFEW Split 1)
| Class ID | Emotion Class | Samples | S2D Baseline (100 ep) | S2D-Mamba (100 ep) | Delta |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0 | **Happy** | 489 | 91.41% | **91.62%** | +0.21% |
| 1 | **Sad** | 379 | 74.93% | **76.25%** | **+1.32%** |
| 2 | **Neutral** | 534 | 74.16% | **76.40%** | **+2.24%** |
| 3 | **Angry** | 435 | 76.96% | **72.64%** | -4.32% |
| 4 | **Surprise** | 294 | 60.88% | **59.18%** | -1.70% |
| 5 | **Disgust** | 29 | 0.00% | **0.00%** | 0.00% |
| 6 | **Fear** | 181 | 16.57% | **16.02%** | -0.55% |

---

## 5. HPC Terminal Commands for Reproduction

Execute the following commands in the HPC terminal (`y_rajeshwar@amritahpc:~/S2D`):

### Step 1: Environment Initialization
```bash
cd ~/S2D
source venv/bin/activate
```

### Step 2: Generate Training Loss Curves
```bash
python review3/plot_loss_curve.py -o review3/epoch_vs_loss.png
```
*Outputs: `review3/epoch_vs_loss.png`*

### Step 3: Generate WAR and UAR Accuracy Curves
```bash
python review3/plot_war_uar_curve.py -o review3/epoch_vs_war_uar.png
```
*Outputs: `review3/epoch_vs_war_uar.png`*

### Step 4: Generate Full Metrics Dashboard (Loss & Accuracy)
```bash
python review3/generate_curves.py --out_dir review3
```
*Outputs: `review3/training_metrics_dashboard.png`*

### Step 5: Generate Spatial Attention Heatmaps (Grad-CAM)
```bash
# Generate heatmap on sample DFEW clip 00001:
python review3/generate_heatmap.py -i 00001 -o review3

# Or generate on an arbitrary video file:
python review3/generate_heatmap.py -i /path/to/video.mp4 -o review3
```
*Outputs:*
* `review3/heatmap_strip.png`: 4-frame temporal sequence with attention overlay.
* `review3/heatmap_comparison.png`: Side-by-side comparison of original frame, heatmap, and overlay.

### Step 6: Run Official Multi-View Evaluation Benchmark
```bash
bash scripts/eval_dfew_mamba.sh 1 test
```
*Outputs: `evaluation_summary.txt` and `predictions.csv` inside the checkpoint directory.*

### Step 7: Run Head-to-Head 3-Way Summary Table
```bash
python scripts/summary_review3.py
```

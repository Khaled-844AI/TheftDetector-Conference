# ShopGuard (Conference Code Release)

Official training, evaluation, Grad-CAM / temporal-attention visualization, and ONNX export code for the IEEE conference paper:

> **ShopGuard: Temporal Attention for Shoplifting Detection with Frozen-Backbone Transfer Learning**  
> Khaled Mouad, Belkacem Khaldi  
> Ecole Supérieure en Informatique 08 mai 1945 (ESI-SBA) / LaBRI-SBA Lab, Sidi Bel Abbes, Algeria

> [!IMPORTANT]
> **Repository Status & Dataset Privacy Notice**
> - This repository is currently **private** and prepared to share only the **implementation code** after the conference.
> - **The video dataset is NOT included and remains private** for two reasons:
>   1. **Ongoing evaluation:** We are still benchmarking and evaluating additional architectures on this corpus.
>   2. **Privacy / unhidden faces:** Faces of individuals appearing in the collected surveillance clips are **not blurred/hidden**.
> - As noted in the paper, access to the dataset may be considered for researchers upon direct request.

---

## Architecture Overview

The `ShopGuard` model (`shopguard_repro.ipynb`) follows a five-stage pipeline over 32 uniformly sampled `224x224` RGB frames per video:

1. **Frozen Spatial Backbone:** `efficientnet_b3` (ImageNet-pretrained via `timm`, `1536`-d pooled features per frame). Keeping the backbone completely frozen avoids BatchNorm statistic corruption and precision collapse on small clip counts.
2. **Temporal Positional Encoding:** Learnable frame position embeddings (`N(0, 0.02)`).
3. **Recurrent Temporal Encoder:** 2-layer BiLSTM (`hidden_size=512`, bidirectional output `1024`-d) with `LayerNorm`.
4. **Temporal Attention Pooling:** 8-head scaled dot-product self-attention (`F.scaled_dot_product_attention`) followed by softmax importance-weighted pooling over timesteps.
5. **Classification Head:** 3-layer MLP (`1024 -> 512 -> 256 -> 2`) with `LayerNorm`, `GELU`, and dropout.

---

## Repository Contents

- [`shopguard_repro.ipynb`](shopguard_repro.ipynb) — End-to-end training, validation, inference (`ShopliftingInference`), temporal attention + Grad-CAM visualization (`visualize_attention`), ONNX export (`export_to_onnx`), and standalone `onnxruntime` inference.
- [`.gitignore`](.gitignore) — Excludes datasets, video files, model checkpoints, LaTeX/PDF manuscripts, reviewer files, and screenshots.

---

## Expected Dataset Directory Structure

Once you obtain or prepare your own labeled dataset, set `Config.DATA_ROOT` in `shopguard_repro.ipynb` to a folder organized as:

```text
<DATA_ROOT>/
├── shop lifters/        # Positive clips (.mp4, .avi, .mov, .mkv)
└── non shop lifters/    # Negative clips (.mp4, .avi, .mov, .mkv)
```

---

## Environment & Dependencies

Key Python dependencies used in `shopguard_repro.ipynb`:

```bash
pip install torch timm albumentations opencv-python-headless numpy pandas scikit-learn matplotlib seaborn psutil onnx onnxscript onnxruntime
```

---

## Usage

1. Open `shopguard_repro.ipynb` (tested in a Kaggle / PyTorch GPU environment).
2. Update `Config.DATA_ROOT` (and optionally `Config.OUTPUT_DIR`) to point to your local dataset and output directory.
3. Run the training cells (`main()`) to train on the stratified 80/20 split (fold 0 of `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
4. Run `visualize_attention(...)` on a local test video to inspect temporal frame attention weights and spatial Grad-CAM heatmaps.
5. Run `export_to_onnx(...)` and the final ONNX inference cell to run CPU inference with `onnxruntime`.

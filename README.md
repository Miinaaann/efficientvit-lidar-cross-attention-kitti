# Edge-Ready Multimodal Object Detection & Distance Estimation (EfficientViT-M0 + LiDAR Cross-Attention)

![Framework](https://img.shields.io/badge/PyTorch-2.6%20%2B%20CUDA%2012.4-EE4C2C)
![Backbone](https://img.shields.io/badge/Backbone-EfficientViT--M0%20(timm)-blue)
![Sensor Fusion](https://img.shields.io/badge/Fusion-Zero--Gated%20Cross--Attention-purple)
![Dataset](https://img.shields.io/badge/Dataset-KITTI%20(1%2C496%20Val)-green)
![License](https://img.shields.io/badge/License-MIT-green)

A lightweight **Camera + LiDAR multimodal perception system** built in **standalone Native PyTorch** for real-time edge autonomous vehicles and robotics. The proposed model pairs an **EfficientViT-M0** visual backbone (`224x224` RGB) with a **PointNet-style MLP** (`1,024` filtered Velodyne HDL-64E LiDAR points) via **Zero-Gated Multi-Head Cross-Attention**, optimizing a **14-channel Distance-Aware Dense Head** (`7x7` grid) with **Complete IoU (CIoU) Loss** and **metric depth regression** (`0–80 m`).

---

## System Architecture

![Proposed Multimodal Architecture](assets/architecture_multimodal.png)

### Cross-Attention & Zero-Gate Mechanism

![Cross-Attention Mechanism](assets/cross_attention_mechanism.png)

1. **Why Zero-Initialized Gating ($\gamma = 0.0$)?**
   Training un-gated camera-LiDAR fusion from scratch causes **feature contamination**: noisy early LiDAR projections corrupt pretrained ImageNet-1K visual features. Initializing a learnable scalar gate $\gamma = 0.0$ in
   $$F_{\text{fused}} = F_{\text{cam}} + \gamma \cdot \text{LayerNorm}(\text{OutProj}(\text{CrossAttn}(Q_{\text{cam}}, K_{\text{lidar}}, V_{\text{lidar}})))$$
   preserves 100% of baseline visual representations at Epoch 1 while allowing smooth cross-modal alignment ($\gamma$ converged stably to **`-0.6104`** at Epoch 32).
2. **LiDAR Preprocessing & Synchronized Augmentation**:
   - Ground-plane removal ($z > -1.5\text{ m}$), forward ROI filtering ($x \in (0, 80]\text{ m}$), metric normalization, and deterministic 1,024-point sampling.
   - **Synchronized Horizontal Flip** ($p = 0.5$) flips image coordinates, bounding boxes, and LiDAR lateral axes ($1.0 - Y$) together.
3. **Two-Stage Fine-Tuning (32 Epochs)**:
   - **Stage 1 (Epochs 1–8)**: Freeze EfficientViT-M0 backbone; warm up PointNet MLP, Cross-Attention, and 14-channel Distance-Aware Head (`lr = 3e-4`, `gamma lr = 5e-4`).
   - **Stage 2 (Epochs 9–32)**: Unfreeze full network with differential learning rates (`backbone lr = 1e-5`, `fusion lr = 1e-4`, `gamma lr = 3e-4`) and Cosine Annealing (`Best Val Loss = 1.6728` at Epoch 31).

---

## Quantitative Evaluation (1,496 KITTI Validation Samples / 7,780 GT Objects)

Evaluated at $\text{IoU} \ge 0.50$ and $\text{Score} \ge 0.20$ across 8 KITTI classes:

| Class / Metric | Baseline 2D (24E) | Initial Fused (24E) | Proposed Zero-Gated (32E) | Relative Gain (Proposed vs Baseline) |
| :--- | :---: | :---: | :---: | :---: |
| **Total True Positives (TP)** | **1,076** (`13.83%`) | **1,249** (`16.05%`) | **1,829** (`23.51%`) | **+70.0% (+753 TP)** |
| `Car` (`5,504` GT) | `16.9%` (`929`) | `19.5%` (`1,074`) | **`28.6%` (`1,576`)** | `+69.6%` |
| `Van` (`548` GT) | `6.0%` (`33`) | `10.2%` (`56`) | **`13.7%` (`75`)** | `+127.3%` |
| `Truck` (`232` GT) | `5.2%` (`12`) | `7.8%` (`18`) | **`19.4%` (`45`)** | `+275.0%` |
| `Pedestrian` (`855` GT) | `6.3%` (`54`) | `6.8%` (`58`) | **`8.0%` (`68`)** | `+25.9%` |
| `Person_sitting` (`46` GT) | **`10.9%` (`5`)** | `8.7%` (`4`) | **`10.9%` (`5`)** | `0.0%` |
| `Cyclist` (`270` GT) | **`4.1%` (`11`)** | `2.6%` (`7`) | `3.7%` (`10`) | `-9.1%` |
| `Tram` (`110` GT) | `22.7%` (`25`) | `20.9%` (`23`) | **`33.6%` (`37`)** | `+48.0%` |
| `Misc` (`215` GT) | `3.3%` (`7`) | `4.2%` (`9`) | **`6.0%` (`13`)** | `+85.7%` |

* **Metric Distance Estimation** (Proposed 32E across `1,937` matched detections): `MAE = 4.41 m`, `RMSE = 6.61 m`.
* **Edge Runtime Profile** (reported on NVIDIA RTX 4050 Laptop GPU): **`18.4 ms` latency (`54.3 FPS`)**, **`1.84 GB` VRAM**, compact ~9.7 MB weights.

### Confusion Matrices (Baseline 24E vs Proposed 32E)

| Baseline 2D (24 Epochs) | Proposed Zero-Gated Multimodal (32 Epochs) |
| :---: | :---: |
| ![Baseline Confusion Matrix](assets/confusion_matrix_baseline.png) | ![Proposed Confusion Matrix](assets/confusion_matrix_proposed.png) |

### Visual Comparison (4-Panel Head-to-Head)

![4-Panel Visual Comparison](assets/visual_comparison_4panel.png)

![Pedestrian Sample Comparison](assets/visual_comparison_pedestrian.png)

---

## Repository Structure

```text
efficientvit-lidar-cross-attention-kitti/
├── notebooks/
│   └── Master_Pipeline_Multimodal_KITTI.ipynb  # Complete training, ablation & evaluation pipeline
├── scripts/
│   └── generate_architecture_diagrams_hd.py    # Script to regenerate architecture diagrams
├── assets/                                     # Architecture diagrams, confusion matrices & 4-panel visuals
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart

1. Install Python dependencies (PyTorch with CUDA + `timm`):
   ```bash
   pip install -r requirements.txt
   ```
2. Download the **KITTI 2D/3D Object Detection** dataset (`image_2`, `velodyne`, `label_2`) and place it under `Dataset/training/` at the repository root (or update `kitti_root` in `notebooks/Master_Pipeline_Multimodal_KITTI.ipynb`).
3. Open and run `notebooks/Master_Pipeline_Multimodal_KITTI.ipynb` sequentially for Baseline 24E, Initial Fused 24E, and Proposed Fine-Tuned 32E experiments.

---

## Authors & Credits

- **Muhammad Minanur Rohman** — EfficientViT-M0 visual backbone integration, Complete IoU (CIoU) Loss formulation, 2-stage Freeze/Unfreeze fine-tuning pipeline, and quantitative evaluation.
- **Muhammad Zaki Firmansyah** — Velodyne LiDAR point cloud preprocessing, Zero-Gated Cross-Attention engineering, synchronized multimodal flip, and qualitative 4-panel evaluation.

## License

Licensed under the [MIT License](LICENSE).

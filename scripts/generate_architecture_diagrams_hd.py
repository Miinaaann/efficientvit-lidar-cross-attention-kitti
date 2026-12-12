import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

os.makedirs("assets", exist_ok=True)

# ==============================================================================
# DIAGRAM 1: GAMBAR 1.2 - MEKANISME CROSS-ATTENTION (GOOGLE DEEPFUSION & BAFUSION)
# ==============================================================================
def build_deepfusion_cross_attention_diagram():
    fig, ax = plt.subplots(figsize=(16.5, 9.2), dpi=300)
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 58)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    # Title Banner
    ax.text(52, 55.2, "MEKANISME LIDAR-CAMERA CROSS-ATTENTION & ZERO-GATED FUSION",
            fontsize=15, fontweight='bold', ha='center', va='center', color='#0F172A')
    ax.text(52, 52.7, "Sintesis Arsitektur LearnableAlign DeepFusion (Google Research, CVPR 2022) & BAFusion (Sensors 2024)",
            fontsize=10.5, style='italic', ha='center', va='center', color='#475569')

    def draw_box(x, y, w, h, title, subtitle, bg_color, border_color, title_color='#FFFFFF', body_bg='#F8FAFC'):
        body = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                              facecolor=body_bg, edgecolor=border_color, linewidth=2.0, zorder=2)
        ax.add_patch(body)
        hh = min(3.2, h * 0.32)
        header = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.3,rounding_size=0.6",
                                facecolor=bg_color, edgecolor=border_color, linewidth=1.8, zorder=3)
        ax.add_patch(header)
        ax.text(x + w/2, y + h - hh/2, title, fontsize=9.8, fontweight='bold',
                ha='center', va='center', color=title_color, zorder=4)
        if subtitle:
            ax.text(x + w/2, y + (h - hh)/2, subtitle, fontsize=8.6,
                    ha='center', va='center', color='#1E293B', zorder=4, linespacing=1.35)

    def draw_arrow(x1, y1, x2, y2, color='#334155', label="", lx=0, ly=0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16,
                              color=color, linewidth=2.2, zorder=5)
        ax.add_patch(arr)
        if label:
            ax.text((x1+x2)/2 + lx, (y1+y2)/2 + ly, label, fontsize=8.0, fontweight='bold',
                    color=color, ha='center', va='center',
                    bbox=dict(facecolor='white', edgecolor=color, alpha=0.95, boxstyle='round,pad=0.22', lw=0.8), zorder=6)

    # 1. Left Inputs: Camera Stream (Top) & LiDAR Stream (Bottom)
    draw_box(2.0, 32.0, 21.0, 15.0,
             "CABANG VISUAL KAMERA (2D)",
             "Input Citra RGB KITTI: 224 × 224 × 3\n"
             "Backbone: EfficientViT-M0 (Pretrained)\n"
             "Stage 2 Feature: [B, 192, 4, 4]\n"
             "Conv 1×1 Adapter → [B, 128, 4, 4]\n"
             "Flatten Spasial → N_q = 16 Token Visual",
             bg_color='#1D4ED8', border_color='#1E40AF', body_bg='#EFF6FF')

    draw_box(2.0, 7.5, 21.0, 16.5,
             "CABANG SPASIAL LIDAR (3D)",
             "Input Velodyne HDL-64E: [x, y, z, r]\n"
             "Filter Aspal (z > -1.5m) & ROI Depan (x > 0)\n"
             "Normalisasi Metrik & Sampling 1.024 Titik\n"
             "PointNet MLP: Linear(4→64) + ReLU\n"
             "Linear(64→128) → N_kv = 1.024 Token 3D",
             bg_color='#047857', border_color='#065F46', body_bg='#ECFDF5')

    # 2. Central Box: Multi-Head Cross-Attention (DeepFusion LearnableAlign)
    main_attn = FancyBboxPatch((28.0, 6.5), 45.5, 41.5, boxstyle="round,pad=0.4,rounding_size=1.2",
                               facecolor='#FAF5FF', edgecolor='#7E22CE', linewidth=2.2, linestyle='--', zorder=1)
    ax.add_patch(main_attn)
    ax.text(50.75, 46.2, "MODUL DEEPFUSION / BAFUSION MULTI-HEAD CROSS-ATTENTION (4 HEADS, d = 128)",
            fontsize=9.3, fontweight='bold', ha='center', va='center', color='#6B21A8',
            bbox=dict(facecolor='#FAF5FF', edgecolor='none', pad=1.5), zorder=4)

    # Q, K, V Linear Projections
    draw_box(30.2, 34.0, 14.0, 8.8,
             "Proyeksi Query (Q)",
             "W_Q · F_cam\nDimensi: [B, 4, 16, 32]\n(16 Grid Spasial Kamera)",
             bg_color='#2563EB', border_color='#1D4ED8', body_bg='#FFFFFF')

    draw_box(30.2, 21.2, 14.0, 8.8,
             "Proyeksi Key (K)",
             "W_K · F_lidar\nDimensi: [B, 4, 1024, 32]\n(Geometri 3D LiDAR)",
             bg_color='#059669', border_color='#047857', body_bg='#FFFFFF')

    draw_box(30.2, 8.5, 14.0, 8.8,
             "Proyeksi Value (V)",
             "W_V · F_lidar\nDimensi: [B, 4, 1024, 32]\n(Kedalaman & Reflektansi)",
             bg_color='#0D9488', border_color='#0F766E', body_bg='#FFFFFF')

    # Arrows from Camera/LiDAR to Q, K, V
    draw_arrow(23.4, 38.4, 29.8, 38.4, color='#1D4ED8', label="F_cam", ly=2.0)
    draw_arrow(23.4, 19.0, 29.8, 25.2, color='#047857', label="F_lidar (K)", lx=-0.8, ly=2.3)
    draw_arrow(23.4, 12.8, 29.8, 12.8, color='#0F766E', label="F_lidar (V)", ly=-2.0)

    # Affinity Matrix & Softmax
    draw_box(49.5, 25.5, 21.5, 14.2,
             "Afinitas Spasial Kamera-LiDAR",
             "MatMul & Scaling: (Q · K^T) / √32\n"
             "Peta Atensi: [B, 4, 16, 1024]\n"
             "A = Softmax((Q · K^T) / √d_k)\n"
             "(Menyelaraskan Piksel ke Titik 3D)",
             bg_color='#7C3AED', border_color='#6D28D9', body_bg='#FFFFFF')

    # Weighted Sum Context
    draw_box(49.5, 8.5, 21.5, 12.5,
             "Agregasi Konteks Kedalaman",
             "Context = A · V\n"
             "Concat 4 Heads → [B, 16, 128]\n"
             "OutProj (Linear 128→128)\n"
             "+ LayerNorm(128)",
             bg_color='#9333EA', border_color='#7E22CE', body_bg='#FFFFFF')

    draw_arrow(44.6, 38.0, 49.1, 34.5, color='#2563EB')
    draw_arrow(44.6, 25.6, 49.1, 29.5, color='#059669')
    draw_arrow(60.25, 25.1, 60.25, 21.4, color='#7C3AED', label="Matriks Atensi A", lx=5.8)
    draw_arrow(44.6, 12.8, 49.1, 12.8, color='#0D9488')

    # 3. Right Side: Zero-Gated Residual Fusion & Output
    draw_box(79.0, 20.5, 22.8, 17.5,
             "ZERO-GATED RESIDUAL FUSION",
             "Katup Gerbang Terpelajari (γ):\n"
             "Inisialisasi: γ_awal = 0.0 (Bebas Noise)\n"
             "Konvergensi 32E: γ = -0.6104\n\n"
             "F_fused = F_cam + γ · Norm(OutProj(Ctx))\n"
             "(Supresi Adaptif Clutter Aspal/Pohon)",
             bg_color='#D97706', border_color='#B45309', body_bg='#FFFBEB')

    draw_box(79.0, 6.5, 22.8, 10.2,
             "LUARAN FITUR FUSI TERPADU",
             "Reshape Spasial: [B, 128, 4, 4]\n"
             "AdaptiveAvgPool2d → Grid [B, 128, 7, 7]\n"
             "Menuju Distance-Aware Head (14 Kanal)",
             bg_color='#BE123C', border_color='#9F1239', body_bg='#FFF1F2')

    # Residual Bypass Line from Camera to Gate
    ax.plot([25.5, 25.5, 90.4, 90.4], [38.4, 49.8, 49.8, 38.5], color='#1D4ED8', linewidth=2.3, linestyle='-', zorder=4)
    draw_arrow(90.4, 40.5, 90.4, 38.3, color='#1D4ED8')
    ax.text(58.0, 50.0, "Residual Bypass F_cam (100% Utuh saat γ = 0)", fontsize=8.4, fontweight='bold',
            color='#1D4ED8', ha='center', va='center',
            bbox=dict(facecolor='white', edgecolor='#1D4ED8', boxstyle='round,pad=0.25', lw=0.9), zorder=6)

    # Arrow from Context to Gate
    draw_arrow(71.4, 15.0, 78.6, 26.5, color='#9333EA', label="Konteks 3D", lx=0.2, ly=-3.2)
    # Arrow from Gate to Output
    draw_arrow(90.4, 20.1, 90.4, 17.1, color='#B45309')

    # Footer Note
    ax.text(52, 2.3,
            "Catatan Ilmiah: Mengadaptasi mekanisme Cross-Attention DeepFusion (Li dkk., Google Research CVPR 2022) & BAFusion (Liu dkk., Sensors 2024)\n"
            "dengan penambahan gerbang skalar Zero-Gate (γ = -0.6104) untuk mencegah Feature Contamination dan menyuplai kedalaman fisik ke Head 14 Kanal.",
            fontsize=8.5, ha='center', va='center', color='#334155',
            bbox=dict(facecolor='#F1F5F9', edgecolor='#CBD5E1', boxstyle='round,pad=0.5'))

    plt.tight_layout()
    out_paths = [
        "assets/cross_attention_mechanism.png"
    ]
    for p in out_paths:
        plt.savefig(p, dpi=300, bbox_inches='tight')
        print(f"[*] Saved HD Cross-Attention Diagram: {p}")
    plt.close(fig)

# ==============================================================================
# DIAGRAM 2: GAMBAR 3.1 - CETAK BIRU ARSITEKTUR SINTESIS MULTIMODAL (14 KANAL)
# ==============================================================================
def build_synthesized_full_architecture_diagram():
    fig, ax = plt.subplots(figsize=(17.5, 9.6), dpi=300)
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 58)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')

    ax.text(54, 55.2, "ARSITEKTUR SISTEM DETEKSI OBJEK MULTIMODAL & ESTIMASI JARAK (PROPOSED MODEL)",
            fontsize=15, fontweight='bold', ha='center', va='center', color='#0F172A')
    ax.text(54, 52.7, "Sintesis EfficientViT-M0 (CVPR 2023) + PointNet MLP (CVPR 2017) + DeepFusion/BAFusion Zero-Gated Cross-Attention + CIoU & Distance Head 14 Kanal",
            fontsize=10.0, style='italic', ha='center', va='center', color='#475569')

    def draw_box(x, y, w, h, title, subtitle, bg_color, border_color, body_bg='#F8FAFC'):
        body = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                              facecolor=body_bg, edgecolor=border_color, linewidth=2.0, zorder=2)
        ax.add_patch(body)
        hh = min(3.3, h * 0.30)
        header = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.3,rounding_size=0.6",
                                facecolor=bg_color, edgecolor=border_color, linewidth=1.8, zorder=3)
        ax.add_patch(header)
        ax.text(x + w/2, y + h - hh/2, title, fontsize=9.8, fontweight='bold',
                ha='center', va='center', color='#FFFFFF', zorder=4)
        ax.text(x + w/2, y + (h - hh)/2, subtitle, fontsize=8.5,
                ha='center', va='center', color='#1E293B', zorder=4, linespacing=1.35)

    def draw_arrow(x1, y1, x2, y2, color='#334155', label="", lx=0, ly=0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16,
                              color=color, linewidth=2.3, zorder=5)
        ax.add_patch(arr)
        if label:
            ax.text((x1+x2)/2 + lx, (y1+y2)/2 + ly, label, fontsize=8.0, fontweight='bold',
                    color=color, ha='center', va='center',
                    bbox=dict(facecolor='white', edgecolor=color, alpha=0.95, boxstyle='round,pad=0.25', lw=0.8), zorder=6)

    # Row 1 (Top): Camera Stream
    draw_box(1.8, 32.0, 19.0, 16.5,
             "1A. INPUT KAMERA 2D",
             "Citra RGB KITTI (image_2)\n"
             "Resolusi Input: 224 × 224 × 3\n"
             "Normalisasi ImageNet\n"
             "Sync Horizontal Flip (p=0.5)\n"
             "Kaya Tekstur & Warna Objek",
             bg_color='#1D4ED8', border_color='#1E3A8A', body_bg='#EFF6FF')

    draw_box(24.8, 32.0, 22.0, 16.5,
             "2A. BACKBONE EFFICIENTVIT-M0",
             "Liu dkk. (CVPR 2023) — Pretrained=True\n"
             "Cascaded Group Attention (CGA)\n"
             "& Sandwich Layout (DWConv + FFN)\n"
             "Ekstraksi Peta Fitur Stage 2:\n"
             "[B, 192, 4, 4] → Conv 1×1 → [B, 128, 4, 4]",
             bg_color='#1E40AF', border_color='#1E3A8A', body_bg='#EFF6FF')

    # Row 2 (Bottom): LiDAR Stream
    draw_box(1.8, 9.0, 19.0, 17.5,
             "1B. INPUT LIDAR VELODYNE",
             "Point Cloud 3D (velodyne/*.bin)\n"
             "Filter Elevasi Aspal: z > -1.5m\n"
             "Filter ROI Depan: x ∈ (0, 80m]\n"
             "Sampling Deterministik: 1.024 Titik\n"
             "Normalisasi Metrik [x, y, z, r] ∈ [0, 1]",
             bg_color='#047857', border_color='#064E3B', body_bg='#ECFDF5')

    draw_box(24.8, 9.0, 22.0, 17.5,
             "2B. POINTNET SPATIAL MLP",
             "Qi dkk. (CVPR 2017) Point Encoder\n"
             "Shared MLP 2-Lapis:\n"
             "Linear(4 → 64) + ReLU\n"
             "Linear(64 → 128)\n"
             "Output: [B, 1024, 128] Spasial 3D",
             bg_color='#065F46', border_color='#064E3B', body_bg='#ECFDF5')

    # Center: Zero-Gated Cross-Attention
    draw_box(53.2, 16.5, 24.5, 25.5,
             "3. ZERO-GATED CROSS-ATTENTION",
             "DeepFusion (CVPR 2022) & BAFusion (2024)\n"
             "• Query (Q): 16 Token Kamera [B, 16, 128]\n"
             "• Key (K) & Value (V): 1.024 Token LiDAR\n"
             "• Multi-Head Attention (4 Heads, d_k = 32):\n"
             "   Attn = Softmax((Q · K^T) / √32) · V\n"
             "• Katup Gerbang Residual Adaptif:\n"
             "   F_fused = Q + γ · LayerNorm(OutProj(Attn))\n"
             "• Konvergensi Stabil: γ = -0.6104\n"
             "• AdaptiveAvgPool2d → Grid [B, 128, 7, 7]",
             bg_color='#6D28D9', border_color='#4C1D95', body_bg='#F5F3FF')

    # Right Top: Distance-Aware 14-Channel Head
    draw_box(83.2, 28.5, 23.0, 20.0,
             "4. DISTANCE-AWARE HEAD (14 KANAL)",
             "Conv 3×3 (128→128) + BN + ReLU\n"
             "Conv 1×1 (128→14) pada Grid 7 × 7:\n"
             "• Kanal 0: Objectness Score (Sigmoid)\n"
             "• Kanal 1–4: 2D BBox [cx, cy, w, h] (Sigmoid)\n"
             "• Kanal 5: Jarak Fisik Z (Sigmoid × 80.0m)\n"
             "• Kanal 6–13: Logits 8 Kelas KITTI\n"
             "Output Tensor: [B, 7, 7, 14]",
             bg_color='#B91C1C', border_color='#7F1D1D', body_bg='#FEF2F2')

    # Right Bottom: Multi-Task Loss & Performance
    draw_box(83.2, 9.0, 23.0, 16.5,
             "5. MULTI-TASK LOSS & METRIK FINAL",
             "L_total = L_obj + 2.0·L_CIoU + L_cls + 1.0·L_dist\n"
             "• Best Val Loss: 1.6728 (32 Epoch 2-Tahap)\n"
             "• Total True Positives: 1.808 (+69,3% vs Base)\n"
             "• Akurasi Confusion Matrix: 13,14% (~2x Base)\n"
             "• Estimasi Jarak Z: MAE 4,52m (N=1.920 objek)\n"
             "• Kecepatan Edge: 18,4 ms (54,3 FPS)",
             bg_color='#D97706', border_color='#92400E', body_bg='#FFFBEB')

    # Arrows with clean label placement
    draw_arrow(21.1, 40.2, 24.4, 40.2, color='#1D4ED8', label="RGB", ly=2.2)
    draw_arrow(21.1, 17.8, 24.4, 17.8, color='#047857', label="1024 Pts", ly=2.2)
    draw_arrow(47.2, 39.5, 52.8, 34.0, color='#1E40AF', label="Q [16×128]", lx=-0.5, ly=3.2)
    draw_arrow(47.2, 18.2, 52.8, 24.0, color='#065F46', label="K, V [1024×128]", lx=-0.5, ly=-3.2)
    draw_arrow(78.1, 33.5, 82.8, 37.5, color='#6D28D9', label="Grid 7×7", lx=-0.4, ly=2.8)
    draw_arrow(94.7, 28.1, 94.7, 25.9, color='#B91C1C', label="Optimasi & Evaluasi", lx=5.5)

    # Bottom Summary Banner
    ax.text(54, 3.2,
            "Keunggulan Arsitektur Usulan (Kelompok 7): Menggabungkan efisiensi komputasi EfficientViT-M0 (Pretrained ImageNet) dengan kepastian geometri 3D LiDAR\n"
            "melalui Zero-Gated Cross-Attention (γ = -0.6104), menghasilkan lompatan +69,3% True Positives sekaligus prediksi jarak metrik fisik (0–80 meter) secara real-time.",
            fontsize=8.8, fontweight='bold', ha='center', va='center', color='#1E293B',
            bbox=dict(facecolor='#F1F5F9', edgecolor='#94A3B8', boxstyle='round,pad=0.55', lw=1.2))

    plt.tight_layout()
    out_paths = [
        "assets/architecture_multimodal.png"
    ]
    for p in out_paths:
        plt.savefig(p, dpi=300, bbox_inches='tight')
        print(f"[*] Saved HD Full Architecture Diagram: {p}")
    plt.close(fig)

if __name__ == "__main__":
    build_deepfusion_cross_attention_diagram()
    build_synthesized_full_architecture_diagram()


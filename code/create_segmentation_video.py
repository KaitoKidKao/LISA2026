"""
create_segmentation_video.py - Generate 4-Panel Axial Z-Slice Segmentation Video (.mp4)
Matching the LISA Challenge 2025 official visualization format.
"""

import os
import glob
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import imageio

CLASS_LABELS = {
    1: 'C1 Hippocampus L',
    2: 'C2 Hippocampus R',
    3: 'C3 Lateral Ventricle L',
    4: 'C4 Lateral Ventricle R',
    5: 'C5 Caudate L',
    6: 'C6 Caudate R',
    7: 'C7 Putamen/Lentiform L',
    8: 'C8 Putamen/Lentiform R',
    9: 'C9 Thalamus L',
    10: 'C10 Thalamus R',
    11: 'C11 Corpus Callosum'
}

# 11 Distinct vibrant colors matching the competition video format
COLORS = [
    'none',                  # 0: Background
    '#E6194B', '#3CB44B',    # 1: HippocampusL, 2: HippocampusR
    '#FFE119', '#4363D8',    # 3: VentricleL, 4: VentricleR
    '#F58231', '#911EB4',    # 5: CaudateL, 6: CaudateR
    '#46F0F0', '#F032E6',    # 7: LentiformL, 8: LentiformR
    '#BCF60C', '#FABED4',    # 9: ThalamusL, 10: ThalamusR
    '#008080'                # 11: CorpusCallosum
]

def generate_mri_segmentation_video(
    ciso_path, 
    gt_path, 
    pred_path, 
    lf_seg_path=None, 
    subject_id="LISA_0005", 
    output_mp4="segmentation_output.mp4", 
    fps=8
):
    """
    Generates a 4-panel axial Z-slice animation MP4 video matching the competition format.
    Panels:
      Top-Left: ULF MRI (z=...)
      Top-Right: LF labels (direct ULF annot.)
      Bottom-Left: GT (HF co-registered)
      Bottom-Right: Model prediction
    """
    if not os.path.exists(ciso_path):
        raise FileNotFoundError(f"Image file not found: {ciso_path}")
    if not os.path.exists(gt_path):
        raise FileNotFoundError(f"GT file not found: {gt_path}")
    if not os.path.exists(pred_path):
        raise FileNotFoundError(f"Prediction file not found: {pred_path}")

    img_3d = nib.load(ciso_path).get_fdata()
    gt_3d = nib.load(gt_path).get_fdata()
    pred_3d = nib.load(pred_path).get_fdata()
    lf_3d = nib.load(lf_seg_path).get_fdata() if (lf_seg_path and os.path.exists(lf_seg_path)) else None

    cmap = ListedColormap(COLORS)
    
    # Determine slice range containing non-zero labels
    nz_z = np.where(gt_3d > 0)[2]
    if len(nz_z) == 0:
        nz_z = np.where(pred_3d > 0)[2]
        
    start_z = max(0, np.min(nz_z) - 3) if len(nz_z) > 0 else 0
    end_z = min(img_3d.shape[2] - 1, np.max(nz_z) + 3) if len(nz_z) > 0 else img_3d.shape[2] - 1

    frames = []
    legend_patches = [mpatches.Patch(color=COLORS[i], label=f"{CLASS_LABELS[i]}") for i in range(1, 12)]

    fig = plt.figure(figsize=(12, 8), facecolor='black')

    for z in range(start_z, end_z + 1, 1):
        fig.clf()
        fig.patch.set_facecolor('black')
        
        ax1 = fig.add_subplot(2, 2, 1, facecolor='black')
        ax2 = fig.add_subplot(2, 2, 2, facecolor='black')
        ax3 = fig.add_subplot(2, 2, 3, facecolor='black')
        ax4 = fig.add_subplot(2, 2, 4, facecolor='black')

        slice_img = img_3d[:, :, z].T
        slice_gt = gt_3d[:, :, z].T
        slice_pred = pred_3d[:, :, z].T
        slice_lf = lf_3d[:, :, z].T if lf_3d is not None else None

        # Panel 1: ULF MRI
        ax1.imshow(slice_img, cmap='gray', origin='lower')
        ax1.set_title(f"ULF MRI (z={z})", color='white', fontsize=12, fontweight='bold', pad=8)
        ax1.axis('off')

        # Panel 2: LF labels (direct ULF annot.)
        ax2.imshow(slice_img, cmap='gray', origin='lower')
        if slice_lf is not None:
            ax2.imshow(np.ma.masked_where(slice_lf == 0, slice_lf), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
        ax2.set_title("LF labels (direct ULF annot.)", color='#FFE119', fontsize=12, fontweight='bold', pad=8)
        ax2.axis('off')

        # Panel 3: GT (HF co-registered)
        ax3.imshow(slice_img, cmap='gray', origin='lower')
        ax3.imshow(np.ma.masked_where(slice_gt == 0, slice_gt), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
        ax3.set_title("GT (HF co-registered)", color='#46F0F0', fontsize=12, fontweight='bold', pad=8)
        ax3.axis('off')

        # Panel 4: Model prediction
        ax4.imshow(slice_img, cmap='gray', origin='lower')
        ax4.imshow(np.ma.masked_where(slice_pred == 0, slice_pred), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
        ax4.set_title("Model prediction", color='#3CB44B', fontsize=12, fontweight='bold', pad=8)
        ax4.axis('off')

        fig.suptitle(f"LISA {subject_id} — Infant Brain Segmentation on ULF 0.064 T MRI", color='white', fontsize=15, fontweight='bold', y=0.98)
        
        # Legend placement
        fig.legend(handles=legend_patches, loc='center right', bbox_to_anchor=(0.99, 0.5), facecolor='black', edgecolor='none', labelcolor='white', fontsize=8)

        plt.tight_layout(rect=[0, 0, 0.82, 0.95])
        fig.canvas.draw()
        
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba[:, :, :3])

    plt.close(fig)
    imageio.mimsave(output_mp4, frames, fps=fps)
    print(f"🎉 Successfully created MP4 animation: '{output_mp4}' ({len(frames)} frames)")
    return output_mp4

if __name__ == '__main__':
    print("create_segmentation_video.py module loaded successfully.")

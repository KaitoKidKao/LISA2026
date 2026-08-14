"""
render_trained_monai_videos.py - Load Pre-trained MONAI Weights & Render Aligned 4-Panel MP4 Videos
Generates dynamic Z-slice sweep animation (.mp4) matching LISA_0005_axial.mp4 format.
"""

import os
import glob
import numpy as np
import nibabel as nib
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import imageio

import monai
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    NormalizeIntensityd,
    EnsureTyped
)
from monai.inferers import sliding_window_inference
from monai.networks.nets import SegResNet

CLASS_LABELS_VID = {
    1: 'C1 Hippocampus L', 2: 'C2 Hippocampus R',
    3: 'C3 Lateral Ventricle L', 4: 'C4 Lateral Ventricle R',
    5: 'C5 Caudate L', 6: 'C6 Caudate R',
    7: 'C7 Putamen/Lentiform L', 8: 'C8 Putamen/Lentiform R',
    9: 'C9 Thalamus L', 10: 'C10 Thalamus R',
    11: 'C11 Corpus Callosum'
}

COLORS_VID = [
    'none',
    '#E6194B', '#3CB44B',
    '#FFE119', '#4363D8',
    '#F58231', '#911EB4',
    '#46F0F0', '#F032E6',
    '#BCF60C', '#FABED4',
    '#008080'
]

def load_monai_model(checkpoint_path, device='cuda', patch_size=(96, 96, 96)):
    model = SegResNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=12,
        init_filters=16,
        blocks_down=[1, 2, 2, 4],
        blocks_up=[1, 1, 1],
        dropout_prob=0.2,
    ).to(device)
    
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model

def predict_full_volume(model, ciso_path, device='cuda', patch_size=(96, 96, 96)):
    """
    Predicts full 3D segmentation mask WITHOUT CropForegroundd so that spatial dimensions (X, Y, Z)
    and slice indexing match the raw image 100% perfectly.
    """
    vis_tf = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        NormalizeIntensityd(keys=["image"]),
        EnsureTyped(keys=["image"])
    ])
    
    item = vis_tf({"image": ciso_path})
    img_tensor = item["image"].unsqueeze(0).to(device)
    
    with torch.no_grad():
        try:
            with torch.amp.autocast('cuda'):
                out_logits = sliding_window_inference(img_tensor, roi_size=patch_size, sw_batch_size=1, predictor=model, overlap=0.5)
        except AttributeError:
            with torch.cuda.amp.autocast():
                out_logits = sliding_window_inference(img_tensor, roi_size=patch_size, sw_batch_size=1, predictor=model, overlap=0.5)
                
        pred_mask = torch.argmax(out_logits, dim=1).cpu().numpy()[0]
        
    return pred_mask

def render_4panel_video(ciso_path, gt_path, pred_3d, lf_path=None, subj_id="LISA_0001", out_mp4="segmentation_sweep.mp4", fps=5, step=2):
    """
    Renders 4-panel axial Z-slice animation sweeping dynamically along Z from start_z to end_z.
    Matching LISA_0005_axial.mp4 sweep behavior exactly.
    """
    img_3d = nib.load(ciso_path).get_fdata()
    gt_3d = nib.load(gt_path).get_fdata() if (gt_path and os.path.exists(gt_path)) else pred_3d
    lf_3d = nib.load(lf_path).get_fdata() if (lf_path and os.path.exists(lf_path)) else None

    cmap = ListedColormap(COLORS_VID)
    
    # Extract Z-range containing brain structures from full uncropped GT volume
    nz_z = np.where(gt_3d > 0)[2]
    if len(nz_z) == 0:
        nz_z = np.where(pred_3d > 0)[2]
        
    start_z = max(0, int(np.min(nz_z)) - 4) if len(nz_z) > 0 else 30
    end_z = min(img_3d.shape[2] - 1, int(np.max(nz_z)) + 4) if len(nz_z) > 0 else img_3d.shape[2] - 30

    print(f"🎬 Sweeping Z-slices from z={start_z} to z={end_z} (step={step})...")

    frames = []
    legend_patches = [mpatches.Patch(color=COLORS_VID[i], label=f"{CLASS_LABELS_VID[i]}") for i in range(1, 12)]
    fig = plt.figure(figsize=(12, 8), facecolor='black')

    for z in range(start_z, end_z + 1, step):
        fig.clf(); fig.patch.set_facecolor('black')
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
        ax1.set_title(f"ULF MRI (z={z})", color='white', fontsize=12, fontweight='bold', pad=8); ax1.axis('off')

        # Panel 2: LF labels (direct ULF annot.)
        ax2.imshow(slice_img, cmap='gray', origin='lower')
        if slice_lf is not None: 
            ax2.imshow(np.ma.masked_where(slice_lf == 0, slice_lf), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
        ax2.set_title("LF labels (direct ULF annot.)", color='#FFE119', fontsize=12, fontweight='bold', pad=8); ax2.axis('off')

        # Panel 3: GT (HF co-registered)
        ax3.imshow(slice_img, cmap='gray', origin='lower')
        ax3.imshow(np.ma.masked_where(slice_gt == 0, slice_gt), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
        ax3.set_title("GT (HF co-registered)", color='#46F0F0', fontsize=12, fontweight='bold', pad=8); ax3.axis('off')

        # Panel 4: Model prediction
        ax4.imshow(slice_img, cmap='gray', origin='lower')
        ax4.imshow(np.ma.masked_where(slice_pred == 0, slice_pred), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
        ax4.set_title("Model prediction", color='#3CB44B', fontsize=12, fontweight='bold', pad=8); ax4.axis('off')

        fig.suptitle(f"LISA {subj_id} — Infant Brain Segmentation on ULF 0.064 T MRI", color='white', fontsize=15, fontweight='bold', y=0.98)
        fig.legend(handles=legend_patches, loc='center right', bbox_to_anchor=(0.99, 0.5), facecolor='black', edgecolor='none', labelcolor='white', fontsize=8)
        plt.tight_layout(rect=[0, 0, 0.82, 0.95])
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(rgba[:, :, :3])

    plt.close(fig)
    imageio.mimsave(out_mp4, frames, fps=fps)
    print(f"🎉 Video MP4 xuất thành công: '{out_mp4}' ({len(frames)} frames sweep)")
    return out_mp4

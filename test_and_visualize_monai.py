"""
test_and_visualize_monai.py - Comprehensive 4-Panel Multi-Slice Gallery Generator supporting ALL slices
Loads MONAI 5-Fold Ensemble checkpoints, predicts 3D segmentation, evaluates 5 metrics, and exports full-resolution PNG galleries and NIfTI predictions.
"""

import os
import glob
import numpy as np
import nibabel as nib
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from scipy.ndimage import distance_transform_edt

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

CLASS_NAMES = {
    1: 'HippocampusL', 2: 'HippocampusR',
    3: 'VentricleL', 4: 'VentricleR',
    5: 'CaudateL', 6: 'CaudateR',
    7: 'LentiformL', 8: 'LentiformR',
    9: 'ThalamusL', 10: 'ThalamusR',
    11: 'CorpusCallosum'
}

COLORS = [
    'none',                  # 0: Background
    '#E6194B', '#3CB44B',    # 1: HippocampusL, 2: HippocampusR
    '#FFE119', '#4363D8',    # 3: VentricleL, 4: VentricleR
    '#F58231', '#911EB4',    # 5: CaudateL, 6: CaudateR
    '#46F0F0', '#F032E6',    # 7: LentiformL, 8: LentiformR
    '#BCF60C', '#FABED4',    # 9: ThalamusL, 10: ThalamusR
    '#008080'                # 11: CorpusCallosum
]

def load_all_fold_models(checkpoint_dir_or_list, device='cuda', patch_size=(96, 96, 96)):
    models = []
    if isinstance(checkpoint_dir_or_list, str):
        ckpt_files = sorted(glob.glob(os.path.join(checkpoint_dir_or_list, "**", "monai_segresnet_fold*_best.pth"), recursive=True))
    else:
        ckpt_files = checkpoint_dir_or_list

    for ckpt in ckpt_files:
        print(f"📦 Loading MONAI fold weight: {ckpt}")
        model = SegResNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=12,
            init_filters=16,
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
            dropout_prob=0.2,
        ).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        models.append(model)
        
    return models

def ensemble_predict_subject(models, ciso_path, device='cuda', patch_size=(96, 96, 96)):
    """
    Runs sliding window inference across all fold models and averages the Softmax probability maps.
    """
    vis_tf = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        NormalizeIntensityd(keys=["image"]),
        EnsureTyped(keys=["image"])
    ])
    
    item = vis_tf({"image": ciso_path})
    img_tensor = item["image"].unsqueeze(0).to(device)
    
    prob_accum = None
    with torch.no_grad():
        for i, model in enumerate(models):
            try:
                with torch.amp.autocast('cuda'):
                    logits = sliding_window_inference(img_tensor, roi_size=patch_size, sw_batch_size=1, predictor=model, overlap=0.5)
            except AttributeError:
                with torch.cuda.amp.autocast():
                    logits = sliding_window_inference(img_tensor, roi_size=patch_size, sw_batch_size=1, predictor=model, overlap=0.5)
                    
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            if prob_accum is None:
                prob_accum = probs
            else:
                prob_accum += probs
                
    prob_accum /= len(models)
    pred_mask = np.argmax(prob_accum, axis=0)
    return pred_mask

def compute_metrics_subject(pred_array, gt_array):
    results = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        p_cls = (pred_array == cls_id).astype(np.uint8)
        g_cls = (gt_array == cls_id).astype(np.uint8)
        
        intersection = np.sum(p_cls * g_cls)
        total = np.sum(p_cls) + np.sum(g_cls)
        dsc = 1.0 if total == 0 else (2.0 * intersection) / float(total)
        
        v_p, v_g = np.sum(p_cls), np.sum(g_cls)
        rve = 0.0 if v_g == 0 else abs(v_p - v_g) / float(v_g)
        
        if not np.any(p_cls) or not np.any(g_cls):
            hd95, assd = 100.0, 50.0
        else:
            dt_g = distance_transform_edt(g_cls == 0)
            dt_p = distance_transform_edt(p_cls == 0)
            d_p2g = dt_g[p_cls > 0]
            d_g2p = dt_p[g_cls > 0]
            if len(d_p2g) == 0 or len(d_g2p) == 0:
                hd95, assd = 100.0, 50.0
            else:
                all_d = np.concatenate([d_p2g, d_g2p])
                hd95 = np.percentile(all_d, 95)
                assd = np.mean(all_d)
                
        results[cls_name] = {'DSC': dsc, 'HD95': hd95, 'ASSD': assd, 'RVE': rve}
    return results

def render_multislice_4panel_gallery(img_3d, gt_3d, pred_3d, lf_3d=None, axis=2, num_slices='all', subject_id="LISA_0001", axis_name="Axial (Z)", output_dir=None):
    """
    Renders multi-slice 4-panel galleries.
    If num_slices == 'all', it renders EVERY single slice containing brain structures,
    automatically paging 10 slices per high-res PNG file.
    """
    cmap = ListedColormap(COLORS)
    
    nz = np.where(gt_3d > 0 if gt_3d is not None else pred_3d > 0)[axis]
    if len(nz) == 0:
        nz = range(img_3d.shape[axis] // 4, 3 * img_3d.shape[axis] // 4)
        
    start_idx = max(0, int(np.min(nz)))
    end_idx = min(img_3d.shape[axis] - 1, int(np.max(nz)))
    
    if num_slices == 'all' or num_slices is None:
        slice_indices = list(range(start_idx, end_idx + 1))
    else:
        slice_indices = list(np.linspace(start_idx, end_idx, int(num_slices), dtype=int))

    print(f"🖼️ Rendering {len(slice_indices)} slices for {axis_name} axis (from index {start_idx} to {end_idx})...")

    # Chunk into pages of 10 slices per image page
    page_size = 10
    total_pages = (len(slice_indices) + page_size - 1) // page_size

    legend_patches = [mpatches.Patch(color=COLORS[i], label=f"C{i} {CLASS_NAMES[i]}") for i in range(1, 12)]

    for page_idx in range(total_pages):
        page_slices = slice_indices[page_idx * page_size : (page_idx + 1) * page_size]
        n_rows = len(page_slices)

        fig, axes = plt.subplots(n_rows, 4, figsize=(16, 3.8 * n_rows), facecolor='#111111')
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)

        plt.suptitle(f"🧠 LISA Challenge 2025 — {axis_name} Multi-Slice Gallery (Page {page_idx+1}/{total_pages}): Subject {subject_id}", color='white', fontsize=18, fontweight='bold', y=0.995)

        for idx_i, slc_idx in enumerate(page_slices):
            if axis == 2:  # Axial (Z)
                slice_img = img_3d[:, :, slc_idx].T
                slice_gt = gt_3d[:, :, slc_idx].T if gt_3d is not None else None
                slice_pred = pred_3d[:, :, slc_idx].T
                slice_lf = lf_3d[:, :, slc_idx].T if lf_3d is not None else None
                slice_label = f"z={slc_idx}"
            elif axis == 1:  # Coronal (Y)
                slice_img = img_3d[:, slc_idx, :].T
                slice_gt = gt_3d[:, slc_idx, :].T if gt_3d is not None else None
                slice_pred = pred_3d[:, slc_idx, :].T
                slice_lf = lf_3d[:, slc_idx, :].T if lf_3d is not None else None
                slice_label = f"y={slc_idx}"
            else:  # Sagittal (X)
                slice_img = img_3d[slc_idx, :, :].T
                slice_gt = gt_3d[slc_idx, :, :].T if gt_3d is not None else None
                slice_pred = pred_3d[slc_idx, :, :].T
                slice_lf = lf_3d[slc_idx, :, :].T if lf_3d is not None else None
                slice_label = f"x={slc_idx}"

            ax_row = axes[idx_i]

            # Panel 1: ULF MRI
            ax_row[0].imshow(slice_img, cmap='gray', origin='lower')
            ax_row[0].set_title(f"ULF MRI ({slice_label})", color='white', fontsize=11, fontweight='bold')
            ax_row[0].axis('off')

            # Panel 2: LF labels
            ax_row[1].imshow(slice_img, cmap='gray', origin='lower')
            if slice_lf is not None:
                ax_row[1].imshow(np.ma.masked_where(slice_lf == 0, slice_lf), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
            ax_row[1].set_title("LF labels (direct ULF annot.)", color='#FFE119', fontsize=11, fontweight='bold')
            ax_row[1].axis('off')

            # Panel 3: GT (HF co-registered)
            ax_row[2].imshow(slice_img, cmap='gray', origin='lower')
            if slice_gt is not None:
                ax_row[2].imshow(np.ma.masked_where(slice_gt == 0, slice_gt), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
            ax_row[2].set_title("GT (HF co-registered)", color='#46F0F0', fontsize=11, fontweight='bold')
            ax_row[2].axis('off')

            # Panel 4: Model prediction
            ax_row[3].imshow(slice_img, cmap='gray', origin='lower')
            ax_row[3].imshow(np.ma.masked_where(slice_pred == 0, slice_pred), cmap=cmap, vmin=0, vmax=11, alpha=0.6, origin='lower')
            ax_row[3].set_title("Model prediction", color='#3CB44B', fontsize=11, fontweight='bold')
            ax_row[3].axis('off')

        fig.legend(handles=legend_patches, loc='center right', bbox_to_anchor=(0.99, 0.5), facecolor='#111111', edgecolor='none', labelcolor='white', fontsize=9)
        plt.tight_layout(rect=[0, 0, 0.85, 0.98])

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            axis_prefix = axis_name.split()[0].lower()
            save_path = os.path.join(output_dir, f"{subject_id}_{axis_prefix}_gallery_page{page_idx+1}.png")
            plt.savefig(save_path, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none', bbox_inches='tight')
            print(f"  ---> Saved gallery page {page_idx+1}/{total_pages}: '{save_path}'")

        plt.show()

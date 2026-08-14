"""
test_and_visualize_monai.py - Comprehensive 4-Panel Multi-Slice Gallery Generator with Zip Downloader & Robust RVE
Loads MONAI 5-Fold Ensemble checkpoints, predicts 3D segmentation, evaluates 5 metrics, and exports full-resolution PNG galleries and zipped NIfTI predictions.
"""

import os
import glob
import shutil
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
        
        # Safe RVE calculation preventing division by zero or floating point blowup
        v_p, v_g = np.sum(p_cls), np.sum(g_cls)
        if v_g == 0:
            rve = 0.0 if v_p == 0 else 1.0
        else:
            rve = abs(float(v_p) - float(v_g)) / float(v_g)
        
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

def zip_visualization_folder(output_dir, zip_name=None):
    if not os.path.exists(output_dir):
        print(f"⚠️ Thư mục '{output_dir}' không tồn tại!")
        return None
    if zip_name is None:
        zip_name = f"{output_dir.rstrip('/\\\\')}_visualizations"
    zip_path = shutil.make_archive(zip_name, 'zip', output_dir)
    print(f"📦 Đã nén toàn bộ folder thành công! Tải về tại: '{zip_path}'")
    return zip_path

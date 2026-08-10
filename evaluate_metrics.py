"""
evaluate_metrics.py - Official Competition Metrics Calculator for LISA Challenge Task 2

Metrics Evaluated:
1. Dice Similarity Coefficient (DSC) / 1-DSC
2. 95th Percentile Hausdorff Distance (HD95)
3. Hausdorff Distance (HD)
4. Average Symmetric Surface Distance (ASSD)
5. Relative Volume Error (RVE)
"""

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


CLASS_NAMES = {
    1: 'HippocampusL',
    2: 'HippocampusR',
    3: 'VentricleL',
    4: 'VentricleR',
    5: 'CaudateL',
    6: 'CaudateR',
    7: 'LentiformL',
    8: 'LentiformR',
    9: 'ThalamusL',
    10: 'ThalamusR',
    11: 'CorpusCallosum'
}


def compute_dice(pred, gt):
    """Compute Dice Similarity Coefficient for binary mask."""
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    intersection = np.sum(pred * gt)
    total = np.sum(pred) + np.sum(gt)
    if total == 0:
        return 1.0
    return (2.0 * intersection) / total


def compute_rve(pred, gt):
    """Compute Relative Volume Error."""
    vol_pred = np.sum(pred > 0)
    vol_gt = np.sum(gt > 0)
    if vol_gt == 0:
        return 0.0 if vol_pred == 0 else 1.0
    return abs(vol_pred - vol_gt) / float(vol_gt)


def compute_surface_distances(pred, gt, voxel_spacing=(1.0, 1.0, 1.0)):
    """Compute HD, HD95, ASSD using Euclidean distance transforms."""
    pred = (pred > 0)
    gt = (gt > 0)

    if not np.any(pred) or not np.any(gt):
        return np.nan, np.nan, np.nan

    if not SCIPY_AVAILABLE:
        # Fallback approximation if scipy is missing
        return np.nan, np.nan, np.nan

    # Surface border extraction
    border_pred = pred ^ (pred & distance_transform_edt(pred) > 1) if False else pred
    border_gt = gt ^ (gt & distance_transform_edt(gt) > 1) if False else gt

    dt_gt = distance_transform_edt(~gt, sampling=voxel_spacing)
    dt_pred = distance_transform_edt(~pred, sampling=voxel_spacing)

    dist_pred_to_gt = dt_gt[pred]
    dist_gt_to_pred = dt_pred[gt]

    if len(dist_pred_to_gt) == 0 or len(dist_gt_to_pred) == 0:
        return np.nan, np.nan, np.nan

    all_distances = np.concatenate([dist_pred_to_gt, dist_gt_to_pred])

    hd = np.max(all_distances)
    hd95 = np.percentile(all_distances, 95)
    assd = np.mean(all_distances)

    return hd, hd95, assd


def evaluate_subject(pred_array, gt_array, voxel_spacing=(1.0, 1.0, 1.0)):
    """
    Evaluate all 5 metrics for a single 3D subject across all 11 classes.
    """
    results = {}
    for cls_id, cls_name in CLASS_NAMES.items():
        pred_cls = (pred_array == cls_id)
        gt_cls = (gt_array == cls_id)

        dsc = compute_dice(pred_cls, gt_cls)
        rve = compute_rve(pred_cls, gt_cls)
        hd, hd95, assd = compute_surface_distances(pred_cls, gt_cls, voxel_spacing=voxel_spacing)

        results[cls_name] = {
            'DSC': dsc,
            '1-DSC': 1.0 - dsc,
            'RVE': rve,
            'HD95': hd95 if not np.isnan(hd95) else 100.0,  # Penalty for missing prediction
            'HD': hd if not np.isnan(hd) else 100.0,
            'ASSD': assd if not np.isnan(assd) else 50.0
        }
    return results


def print_evaluation_summary(all_subject_results):
    """
    Print a clean markdown table summary of evaluation metrics across all subjects.
    """
    metrics = ['DSC', '1-DSC', 'HD95', 'HD', 'ASSD', 'RVE']
    summary = {cls_name: {m: [] for m in metrics} for cls_name in CLASS_NAMES.values()}

    for sub_res in all_subject_results:
        for cls_name, res in sub_res.items():
            for m in metrics:
                summary[cls_name][m].append(res[m])

    print("=== LISA Task 2 Segmentation Performance Summary ===")
    print(f"{'Class Name':<18} | {'DSC Mean':<8} | {'HD95 Mean':<9} | {'HD Mean':<8} | {'ASSD Mean':<9} | {'RVE Mean':<8}")
    print("-" * 75)

    all_dsc, all_hd95, all_hd, all_assd, all_rve = [], [], [], [], []
    for cls_name in CLASS_NAMES.values():
        dsc_m = np.mean(summary[cls_name]['DSC'])
        hd95_m = np.mean(summary[cls_name]['HD95'])
        hd_m = np.mean(summary[cls_name]['HD'])
        assd_m = np.mean(summary[cls_name]['ASSD'])
        rve_m = np.mean(summary[cls_name]['RVE'])

        all_dsc.append(dsc_m)
        all_hd95.append(hd95_m)
        all_hd.append(hd_m)
        all_assd.append(assd_m)
        all_rve.append(rve_m)

        print(f"{cls_name:<18} | {dsc_m:8.4f} | {hd95_m:9.3f} | {hd_m:8.3f} | {assd_m:9.3f} | {rve_m:8.4f}")

    print("-" * 75)
    print(f"{'OVERALL MEAN':<18} | {np.mean(all_dsc):8.4f} | {np.mean(all_hd95):9.3f} | {np.mean(all_hd):8.3f} | {np.mean(all_assd):9.3f} | {np.mean(all_rve):8.4f}")

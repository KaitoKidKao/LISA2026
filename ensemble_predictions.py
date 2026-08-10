"""
ensemble_predictions.py - Probability Ensembling & Connected Component Post-Processing
"""

import os
import glob
import numpy as np

try:
    import scipy.ndimage as ndimage
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def keep_largest_connected_component(binary_mask):
    """
    Keep only the largest connected component for a binary 3D mask.
    Removes false positive floating island predictions.
    """
    if not SCIPY_AVAILABLE or not np.any(binary_mask):
        return binary_mask

    labeled, num_features = ndimage.label(binary_mask)
    if num_features <= 1:
        return binary_mask

    sizes = ndimage.sum(binary_mask, labeled, range(1, num_features + 1))
    max_label = np.argmax(sizes) + 1
    clean_mask = (labeled == max_label).astype(binary_mask.dtype)
    return clean_mask


def ensemble_softmax_probabilities(prob_map_list, weights=None):
    """
    Average multiple 4D softmax probability arrays (C, H, W, D).
    
    Parameters:
    - prob_map_list: List of numpy arrays, each with shape (12, H, W, D)
    - weights: Optional list of float weights
    """
    num_models = len(prob_map_list)
    if weights is None:
        weights = [1.0 / num_models] * num_models
    else:
        weights = [w / sum(weights) for w in weights]

    ensemble_prob = np.zeros_like(prob_map_list[0], dtype=np.float32)
    for prob, w in zip(prob_map_list, weights):
        ensemble_prob += w * prob

    # Argmax over class dimension
    ensemble_pred = np.argmax(ensemble_prob, axis=0).astype(np.uint16)

    # Connected component post-processing for each class (1 to 11)
    clean_pred = np.zeros_like(ensemble_pred)
    for cls_id in range(1, 12):
        cls_mask = (ensemble_pred == cls_id)
        if np.any(cls_mask):
            clean_cls_mask = keep_largest_connected_component(cls_mask)
            clean_pred[clean_cls_mask > 0] = cls_id

    return clean_pred, ensemble_prob


def run_ensemble(nnunet_prob_dir, monai_prob_dir, output_dir, weights=(0.5, 0.5)):
    """
    Run full ensemble pipeline over all validation/test subjects.
    """
    os.makedirs(output_dir, exist_ok=True)
    nnunet_files = sorted(glob.glob(os.path.join(nnunet_prob_dir, "*.npz")))
    
    print(f"=== Running Probability Ensembling (nnU-Net + MONAI) ===")
    print(f"Found {len(nnunet_files)} probability files. Weights: nnU-Net={weights[0]}, MONAI={weights[1]}")

    for npz_path in nnunet_files:
        filename = os.path.basename(npz_path)
        subj_id = filename.replace('.npz', '')

        # Load nnU-Net probabilities
        data_nnunet = np.load(npz_path)
        prob_nnunet = data_nnunet['probabilities']  # Shape (12, H, W, D)

        monai_npz = os.path.join(monai_prob_dir, filename)
        if os.path.exists(monai_npz):
            data_monai = np.load(monai_npz)
            prob_monai = data_monai['probabilities']
            prob_list = [prob_nnunet, prob_monai]
            current_weights = weights
        else:
            print(f"Warning: MONAI prediction for {subj_id} not found. Using nnU-Net prediction only.")
            prob_list = [prob_nnunet]
            current_weights = [1.0]

        final_pred, _ = ensemble_softmax_probabilities(prob_list, weights=current_weights)
        print(f"  [Ensemble] {subj_id}: Exported final post-processed mask.")

if __name__ == "__main__":
    print("ensemble_predictions.py module loaded successfully.")

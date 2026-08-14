"""
model_monai.py - Model Architectures and Loss Functions for MONAI Pipeline
"""

import torch
import torch.nn as nn

try:
    import monai
    from monai.networks.nets import SegResNet, SwinUNETR, UNETR, DynUNet
    from monai.losses import DiceCELoss, DiceFocalLoss
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


def build_monai_model(model_name="SegResNet", in_channels=1, out_channels=12, img_size=(96, 96, 96)):
    """
    Build 3D Segmentation Neural Network.
    
    Supported model_name options:
    - 'SegResNet': Encoder-Decoder architecture with residual blocks (Fast, Memory efficient).
    - 'SwinUNETR': 3D Swin Transformer encoder + CNN decoder (High performance).
    - 'UNETR': 3D Vision Transformer encoder + CNN decoder.
    """
    if not MONAI_AVAILABLE:
        raise RuntimeError("MONAI is not installed. Please install via 'pip install monai'")

    model_name = model_name.lower()
    
    if model_name == "segresnet":
        model = SegResNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=16,
            blocks_down=[1, 2, 2, 4],
            blocks_up=[1, 1, 1],
            dropout_prob=0.2,
        )
    elif model_name == "swinunetr":
        model = SwinUNETR(
            img_size=img_size,
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=24,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            dropout_path_rate=0.0,
            use_checkpoint=True,
        )
    elif model_name == "unetr":
        model = UNETR(
            in_channels=in_channels,
            out_channels=out_channels,
            img_size=img_size,
            feature_size=16,
            hidden_size=768,
            mlp_dim=3072,
            num_heads=12,
            pos_embed="perceptron",
            norm_name="instance",
            res_block=True,
            dropout_rate=0.0,
        )
    else:
        raise ValueError(f"Unknown model name '{model_name}'. Choose from 'SegResNet', 'SwinUNETR', 'UNETR'.")

    return model


def get_loss_function(loss_name="DiceCELoss", num_classes=12, device=None):
    """
    Get loss function combining Dice Loss and Cross-Entropy for multi-class segmentation.
    """
    if not MONAI_AVAILABLE:
        raise RuntimeError("MONAI is not installed.")

    loss_name = loss_name.lower()
    if loss_name == "diceceloss":
        # Class weights to emphasize smaller structures (Hippocampus: 1, 2; Caudate: 5, 6)
        class_weights = torch.tensor([0.5, 2.0, 2.0, 1.0, 1.0, 1.5, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0])
        if device is not None:
            class_weights = class_weights.to(device)
        criterion = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            squared_pred=True,
            smooth_nr=1e-5,
            smooth_dr=1e-5,
            weight=class_weights,
        )
    elif loss_name == "dicefocalloss":
        criterion = DiceFocalLoss(
            to_onehot_y=True,
            softmax=True,
            squared_pred=True,
            gamma=2.0,
        )
    else:
        raise ValueError(f"Unknown loss_name '{loss_name}'. Choose 'DiceCELoss' or 'DiceFocalLoss'.")

    return criterion

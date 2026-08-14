"""
transforms_monai.py - MONAI 3D Data Pipeline for LISA Challenge Task 2
"""

try:
    import monai
    from monai.transforms import (
        Compose,
        LoadImaged,
        EnsureChannelFirstd,
        CropForegroundd,
        NormalizeIntensityd,
        Orientationd,
        Spacingd,
        RandCropByPosNegLabeld,
        RandAffined,
        Rand3DElasticd,
        RandGaussianNoised,
        RandGaussianSmoothd,
        RandAdjustContrastd,
        RandFlipd,
        CastToTyped,
        EnsureTyped,
    )
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


def get_train_transforms(patch_size=(96, 96, 96), num_samples=4):
    """
    Construct MONAI 3D Training Pipeline with heavy augmentations for low-field MRI.
    """
    if not MONAI_AVAILABLE:
        raise RuntimeError("MONAI is not installed. Please install via 'pip install monai'")

    train_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        # Orientationd(keys=["image", "label"], axcodes="RAS"),
        CropForegroundd(keys=["image", "label"], source_key="image", margin=5),
        NormalizeIntensityd(keys=["image"], subpixel=False),
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=1.0,
            neg=1.0,
            num_samples=num_samples,
            image_key="image",
            image_threshold=0,
        ),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
        RandAffined(
            keys=["image", "label"],
            prob=0.3,
            rotate_range=(0.26, 0.26, 0.26),  # ~15 degrees
            scale_range=(0.1, 0.1, 0.1),
            mode=("bilinear", "nearest"),
        ),
        RandGaussianNoised(keys=["image"], prob=0.2, mean=0.0, std=0.1),
        RandGaussianSmoothd(keys=["image"], prob=0.2, sigma_x=(0.5, 1.5)),
        RandAdjustContrastd(keys=["image"], prob=0.2, gamma=(0.7, 1.5)),
        CastToTyped(keys=["image", "label"], dtype=(np.float32, np.int64) if 'np' in globals() else (monai.utils.torch_type, monai.utils.torch_type)),
        EnsureTyped(keys=["image", "label"]),
    ])
    return train_transforms


def get_val_transforms():
    """
    Construct MONAI 3D Validation Pipeline.
    """
    if not MONAI_AVAILABLE:
        raise RuntimeError("MONAI is not installed. Please install via 'pip install monai'")

    val_transforms = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        CropForegroundd(keys=["image", "label"], source_key="image", margin=5),
        NormalizeIntensityd(keys=["image"], subpixel=False),
        CastToTyped(keys=["image", "label"], dtype=(np.float32, np.int64) if 'np' in globals() else (monai.utils.torch_type, monai.utils.torch_type)),
        EnsureTyped(keys=["image", "label"]),
    ])
    return val_transforms


def get_test_transforms():
    """
    Construct MONAI 3D Test/Inference Pipeline (without label key).
    """
    if not MONAI_AVAILABLE:
        raise RuntimeError("MONAI is not installed. Please install via 'pip install monai'")

    test_transforms = Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        NormalizeIntensityd(keys=["image"], subpixel=False),
        EnsureTyped(keys=["image"]),
    ])
    return test_transforms

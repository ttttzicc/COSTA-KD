from typing import Iterable, Optional, Sequence

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_basic_transform(
    resize: Optional[Sequence[int]] = None,
    normalize_mean: Optional[Iterable[float]] = None,
    normalize_std: Optional[Iterable[float]] = None,
    train_mode: bool = False,
    aug_profile: str = "basic",
    strong_aug: bool = False,
    color_jitter_p: float = 0.8,
    brightness_contrast_p: float = 0.8,
):
    ops = []
    if resize is not None:
        if len(resize) != 2:
            raise ValueError("resize must be [height, width]")
        ops.append(A.Resize(height=int(resize[0]), width=int(resize[1])))
    if train_mode:
        profile = (aug_profile or "basic").lower()
        if profile == "none":
            # 无干预基线：不做任何训练增强，仅保留后续 Normalize + ToTensor
            pass
        elif profile == "remote_sensing_medium":
            # 轻/中度遥感增强：控制色调扰动，避免破坏植被/水体光谱关系。
            ops.extend(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.2),
                    A.RandomRotate90(p=0.5),
                    A.ShiftScaleRotate(
                        shift_limit=0.05,
                        scale_limit=0.10,
                        rotate_limit=15,
                        p=0.5,
                    ),
                    A.ColorJitter(
                        brightness=0.2,
                        contrast=0.2,
                        saturation=0.2,
                        hue=0.05,
                        p=0.6,
                    ),
                    A.OneOf(
                        [
                            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                            A.GaussNoise(var_limit=(5.0, 20.0), p=1.0),
                        ],
                        p=0.3,
                    ),
                ]
            )
        else:
            # 基础增强：保持翻转和旋转，增强几何鲁棒性
            ops.extend(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.2),
                    A.RandomRotate90(p=0.5),
                ]
            )
            if strong_aug:
                # 强增强（旧策略）：默认保留兼容，不在 v6 主线启用。
                ops.extend(
                    [
                        A.ColorJitter(
                            brightness=0.25,
                            contrast=0.25,
                            saturation=0.25,
                            hue=0.15,
                            p=color_jitter_p,
                        ),
                        A.RandomBrightnessContrast(
                            brightness_limit=0.2,
                            contrast_limit=0.2,
                            p=brightness_contrast_p,
                        ),
                    ]
                )
    if normalize_mean is not None and normalize_std is not None:
        ops.append(A.Normalize(mean=normalize_mean, std=normalize_std))
    ops.append(ToTensorV2())
    return A.Compose(ops)

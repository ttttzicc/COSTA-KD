import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .coastline_dataset import CoastlineDataset
from .transforms import build_basic_transform


def build_dataloader(
    split_file: str,
    num_classes: int,
    raw_valid_ids=None,
    train_id_map=None,
    ignore_index: int = 255,
    mask_decode_mode: str = "none",
    raw_id_map=None,
    batch_size: int = 2,
    num_workers: int = 2,
    shuffle: bool = False,
    pin_memory: bool = False,
    resize=None,
    normalize_mean=None,
    normalize_std=None,
    train_mode: bool = False,
    aug_profile: str = "basic",
    strong_aug: bool = False,
    color_jitter_p: float = 0.8,
    brightness_contrast_p: float = 0.8,
    use_class_aware_sampler: bool = False,
    minority_train_ids=None,
    sampler_boost_factor: float = 2.0,
    sampler_num_samples: int = 0,
):
    transform = build_basic_transform(
        resize=resize,
        normalize_mean=normalize_mean,
        normalize_std=normalize_std,
        train_mode=train_mode,
        aug_profile=aug_profile,
        strong_aug=strong_aug,
        color_jitter_p=color_jitter_p,
        brightness_contrast_p=brightness_contrast_p,
    )
    dataset = CoastlineDataset(
        split_file=split_file,
        num_classes=num_classes,
        raw_valid_ids=raw_valid_ids,
        train_id_map=train_id_map,
        ignore_index=ignore_index,
        mask_decode_mode=mask_decode_mode,
        raw_id_map=raw_id_map,
        transform=transform,
        strict_check=True,
        strict_label_check=True,
    )
    sampler = None
    if train_mode and bool(use_class_aware_sampler):
        if minority_train_ids is None:
            minority_train_ids = [1, 3]
        weights = dataset.build_class_aware_sample_weights(
            minority_train_ids=minority_train_ids,
            boost_factor=float(sampler_boost_factor),
        )
        num_samples = int(sampler_num_samples) if int(sampler_num_samples) > 0 else len(weights)
        sampler = WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.double),
            num_samples=num_samples,
            replacement=True,
        )
        # 使用 sampler 时不能再启用 shuffle
        shuffle = False

    loader_kwargs = {}
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **loader_kwargs,
    )
    return dataset, loader

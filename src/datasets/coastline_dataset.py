from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils.pathing import resolve_project_path, resolve_project_path_str


class CoastlineDataset(Dataset):
    def __init__(
        self,
        split_file: str,
        num_classes: int,
        raw_valid_ids=None,
        train_id_map=None,
        ignore_index: int = 255,
        mask_decode_mode: str = "none",
        raw_id_map=None,
        transform=None,
        strict_check: bool = True,
        strict_label_check: bool = False,
    ):
        self.split_file = resolve_project_path(split_file)
        self.num_classes = int(num_classes)
        self.raw_valid_ids = (
            set(int(v) for v in raw_valid_ids) if raw_valid_ids is not None else None
        )
        self.train_id_map = (
            {int(k): int(v) for k, v in train_id_map.items()}
            if train_id_map is not None
            else None
        )
        self.ignore_index = int(ignore_index)
        self.mask_decode_mode = mask_decode_mode
        self.raw_id_map = (
            {int(k): int(v) for k, v in raw_id_map.items()}
            if raw_id_map is not None
            else None
        )
        self.transform = transform
        self.strict_check = strict_check
        self.strict_label_check = strict_label_check
        self.samples = self._load_samples()

        if self.strict_check:
            self._validate_sample_paths()

    def _load_samples(self) -> List[Tuple[str, str]]:
        if not self.split_file.exists():
            raise FileNotFoundError(f"split file not found: {self.split_file}")
        samples: List[Tuple[str, str]] = []
        lines = self.split_file.read_text(encoding="utf-8").splitlines()
        for line_idx, raw in enumerate(lines, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(
                    f"invalid line in {self.split_file} at {line_idx}: {line}"
                )
            samples.append(
                (
                    resolve_project_path_str(parts[0]),
                    resolve_project_path_str(parts[1]),
                )
            )
        if not samples:
            raise ValueError(f"empty split file: {self.split_file}")
        return samples

    def _validate_sample_paths(self) -> None:
        missing = []
        for image_path, mask_path in self.samples:
            if not Path(image_path).exists() or not Path(mask_path).exists():
                missing.append((image_path, mask_path))
        if missing:
            first = missing[0]
            raise FileNotFoundError(
                f"found {len(missing)} missing pairs, first: {first[0]} | {first[1]}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _decode_mask_values(self, mask: np.ndarray, mask_path: str) -> np.ndarray:
        """Decode integer labels without rescaling an ignore code as image intensity."""
        if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
            raise ValueError("Expected one integer channel of class indices")
        if self.mask_decode_mode not in {"auto", "none", "tiff_scaled"}:
            raise ValueError(f"Unsupported mask mode: {self.mask_decode_mode}")
        decoded = mask.astype(np.int64)
        allowed = set(self.raw_id_map or self.raw_valid_ids or ())
        values = set(np.unique(decoded).tolist())
        # Only sub-byte TIFFs may encode packed indices as expanded bytes.
        scaled = self.mask_decode_mode == "tiff_scaled"
        if scaled or (self.mask_decode_mode == "auto" and allowed and values - allowed):
            with Image.open(mask_path) as source:
                bits = source.tag_v2.get(258, (8,)) if source.format == "TIFF" else (8,)
            bits = int(bits[0] if isinstance(bits, tuple) else bits)
            if bits not in (1, 2, 4) or min(values) < 0 or max(values) > 255:
                raise ValueError("Unexpected mask codes or unsupported scaled TIFF depth")
            step = 255 // ((1 << bits) - 1)
            if any(v % step for v in values):
                raise ValueError("Mask values are inconsistent with the packed TIFF depth")
            decoded //= step
            values = set(np.unique(decoded).tolist())
        if allowed and values - allowed:
            raise ValueError(f"Unknown mask codes: {sorted(values - allowed)}")
        if self.raw_id_map is not None:
            mapped = np.empty_like(decoded)
            for src_id, dst_id in self.raw_id_map.items():
                mapped[decoded == src_id] = dst_id
            return mapped
        return decoded

    def _load_mask_array(self, mask_path: str) -> np.ndarray:
        try:
            with Image.open(mask_path) as mask_img:
                mask = np.array(mask_img)
        except Exception:
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            if mask is None:
                raise FileNotFoundError(f"failed to read mask: {mask_path}")
        return self._decode_mask_values(mask=mask, mask_path=mask_path)

    def _remap_raw_to_train(self, raw_mask: torch.Tensor) -> torch.Tensor:
        if self.train_id_map is None:
            return raw_mask.clone()
        train_mask = torch.full_like(raw_mask, fill_value=self.ignore_index)
        for raw_id, train_id in self.train_id_map.items():
            train_mask[raw_mask == raw_id] = train_id
        return train_mask

    def _load_single_sample(self, image_path: str, mask_path: str) -> Dict[str, object]:
        image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"failed to read image: {image_path}")
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        mask = self._load_mask_array(mask_path)

        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"image/mask size mismatch: {image_path} {image.shape[:2]} vs {mask_path} {mask.shape[:2]}"
            )

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image_tensor = transformed["image"]
            mask_arr = transformed["mask"]
            if isinstance(mask_arr, torch.Tensor):
                mask_tensor = mask_arr.long()
            else:
                mask_tensor = torch.from_numpy(mask_arr.astype(np.int64)).long()
        else:
            image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask_tensor = torch.from_numpy(mask.astype(np.int64)).long()

        raw_mask_tensor = mask_tensor.long()
        if self.raw_valid_ids is not None:
            raw_unique = set(int(v) for v in torch.unique(raw_mask_tensor).cpu().tolist())
            invalid_raw = sorted(v for v in raw_unique if v not in self.raw_valid_ids)
            if invalid_raw and self.strict_label_check:
                raise ValueError(
                    f"invalid raw labels found in {mask_path}: {invalid_raw}; allowed={sorted(self.raw_valid_ids)}"
                )

        train_mask_tensor = self._remap_raw_to_train(raw_mask_tensor)
        train_unique = torch.unique(train_mask_tensor)
        valid_train_set = set(range(self.num_classes)) | {self.ignore_index}
        invalid_train = sorted(
            int(v) for v in train_unique.cpu().tolist() if int(v) not in valid_train_set
        )
        if invalid_train and self.strict_label_check:
            raise ValueError(
                f"invalid train labels found in {mask_path}: {invalid_train}; allowed={sorted(valid_train_set)}"
            )

        return {
            "image": image_tensor,
            "raw_mask": raw_mask_tensor,
            "mask": train_mask_tensor,
            "image_path": image_path,
            "mask_path": mask_path,
        }

    def build_class_aware_sample_weights(
        self,
        minority_train_ids: Sequence[int],
        boost_factor: float = 2.0,
        min_pixels: int = 16,
    ) -> List[float]:
        """
        为少数类样本生成采样权重：
        - 含少数类像素的样本给予更高权重
        - 覆盖率越高，权重略增（非线性，避免极端）
        """
        target_ids = set(int(v) for v in minority_train_ids)
        weights: List[float] = []
        for _, mask_path in self.samples:
            raw_mask = self._load_mask_array(mask_path)
            raw_mask_tensor = torch.from_numpy(raw_mask.astype(np.int64)).long()
            train_mask = self._remap_raw_to_train(raw_mask_tensor)
            total_valid = int((train_mask != self.ignore_index).sum().item())
            minority_pixels = 0
            for cid in target_ids:
                minority_pixels += int((train_mask == cid).sum().item())
            if minority_pixels >= int(min_pixels) and total_valid > 0:
                ratio = float(minority_pixels) / float(total_valid)
                # 基础提升 + 按覆盖率轻微附加，不破坏稳定性
                weight = 1.0 + float(boost_factor) * min(ratio * 10.0, 1.0)
            else:
                weight = 1.0
            weights.append(float(weight))
        return weights

    def __getitem__(self, idx: int) -> Dict[str, object]:
        image_path, mask_path = self.samples[idx]
        try:
            return self._load_single_sample(image_path=image_path, mask_path=mask_path)
        except Exception as exc:
            # Substitution would break pairing and bias evaluation.
            raise RuntimeError(f"Failed to load manifest row {idx + 1}") from exc

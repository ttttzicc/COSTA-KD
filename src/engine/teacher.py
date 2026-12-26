from pathlib import Path
from typing import Sequence

import torch
import yaml

from src.models import build_model
from src.utils.pathing import resolve_project_path


def _load_yaml(path: str):
    with open(resolve_project_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class EnsembleTeacher:
    """
    双 teacher 融合输出软标签：
      prob = w1 * prob_t1 + w2 * prob_t2
    """

    def __init__(
        self,
        config1: str,
        ckpt1: str,
        config2: str,
        ckpt2: str,
        num_classes: int,
        device: torch.device,
        weights1: Sequence[float],
        weights2: Sequence[float],
    ):
        self.device = device
        self.num_classes = int(num_classes)
        if len(weights1) != self.num_classes or len(weights2) != self.num_classes:
            raise ValueError("teacher weights length must match num_classes")
        self.w1 = torch.tensor(weights1, dtype=torch.float32, device=device).view(
            1, self.num_classes, 1, 1
        )
        self.w2 = torch.tensor(weights2, dtype=torch.float32, device=device).view(
            1, self.num_classes, 1, 1
        )

        self.teacher1 = self._load_teacher(config1, ckpt1)
        self.teacher2 = self._load_teacher(config2, ckpt2)

    def _load_teacher(self, config_path: str, ckpt_path: str):
        cfg = _load_yaml(config_path)
        model = build_model(cfg["model"], num_classes=self.num_classes).to(self.device)
        ckpt = resolve_project_path(ckpt_path)
        if not ckpt.exists():
            raise FileNotFoundError(f"teacher checkpoint not found: {ckpt}")
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    @torch.no_grad()
    def infer_soft_probs(self, images: torch.Tensor) -> torch.Tensor:
        out1 = self.teacher1(images)
        out2 = self.teacher2(images)
        logit1 = out1["out"] if isinstance(out1, dict) else out1
        logit2 = out2["out"] if isinstance(out2, dict) else out2
        prob1 = torch.softmax(logit1, dim=1)
        prob2 = torch.softmax(logit2, dim=1)
        return self.w1 * prob1 + self.w2 * prob2

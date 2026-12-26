import re
from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn

try:
    from transformers import SegformerConfig, SegformerForSemanticSegmentation
except Exception as exc:  # optional for the local teacher
    _segformer_error = exc
    SegformerConfig = None
    SegformerForSemanticSegmentation = None


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class StandardUNet(nn.Module):
    """
    标准 UNet 基线（编码器-解码器 + skip connection）。
    """

    def __init__(self, num_classes: int, base_ch: int = 32):
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.enc1 = ConvBlock(3, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(2, 2)

        self.bottleneck = ConvBlock(c4, c4 * 2)

        self.up4 = nn.ConvTranspose2d(c4 * 2, c4, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(c4 * 2, c4)
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 * 2, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 * 2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        xb = self.bottleneck(self.pool(x4))

        y4 = self.up4(xb)
        y4 = self.dec4(torch.cat([y4, x4], dim=1))
        y3 = self.up3(y4)
        y3 = self.dec3(torch.cat([y3, x3], dim=1))
        y2 = self.up2(y3)
        y2 = self.dec2(torch.cat([y2, x2], dim=1))
        y1 = self.up1(y2)
        y1 = self.dec1(torch.cat([y1, x1], dim=1))

        logits = self.head(y1)
        return {"out": logits}


class DeepLabV3PlusLike(nn.Module):
    """ResNet50 DeepLabV3+ with an optional boundary head on the shared decoder."""

    def __init__(
        self,
        num_classes: int,
        pretrained_backbone: bool = True,
        replace_bn_for_bs1: bool = True,
        gn_groups: int = 32,
        dg_module: str = "none",
        mixstyle_p: float = 0.5,
        mixstyle_alpha: float = 0.1,
        use_eca: bool = False,
        eca_kernel_size: int = 3,
        use_boundary_aux: bool = False,
    ):
        super().__init__()
        import segmentation_models_pytorch as smp

        self.use_eca = bool(use_eca)
        self.use_boundary_aux = bool(use_boundary_aux)
        decoder_channels = 256
        self.model = smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet" if pretrained_backbone else None,
            decoder_channels=decoder_channels,
            in_channels=3,
            classes=num_classes,
        )
        if replace_bn_for_bs1:
            replaced = _replace_bn_with_gn(self.model, gn_groups=gn_groups)
            print(f"[Model] DeepLabV3+ BN->GN replaced layers: {replaced}")
        self.eca = ECAModule(channels=decoder_channels, k_size=int(eca_kernel_size)) if self.use_eca else nn.Identity()
        self.boundary_head = (
            nn.Conv2d(decoder_channels, 1, kernel_size=1) if self.use_boundary_aux else None
        )
        dg_name = str(dg_module).lower()
        if dg_name == "mixstyle":
            attached = _attach_mixstyle(self.model, p=float(mixstyle_p), alpha=float(mixstyle_alpha))
            print(f"[Model] DeepLabV3+ MixStyle attached layers: {attached}")
        elif dg_name not in {"none", ""}:
            print(f"[WARN][Model] unsupported dg_module={dg_module}, fallback to none")

    def forward(self, x: torch.Tensor):
        if self.boundary_head is None and not self.use_eca:
            return {"out": self.model(x)}

        # SMP 0.5.0 passes the complete feature pyramid to the decoder as one list.
        self.model.check_input_shape(x)
        features = self.model.encoder(x)
        decoded = self.eca(self.model.decoder(features))
        outputs = {"out": self.model.segmentation_head(decoded)}
        if self.boundary_head is not None:
            outputs["aux_boundary"] = F.interpolate(
                self.boundary_head(decoded), size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return outputs


class SegFormerModel(nn.Module):
    """
    SegFormer（MiT-b0/b1/b2）封装，使用 transformers 实现。
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "b0",
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        if SegformerForSemanticSegmentation is None or SegformerConfig is None:
            raise ImportError(
                "SegFormer requires compatible PyTorch and Transformers packages. "
                "Install requirements-training.txt in a separate environment."
            ) from _segformer_error

        model_map = {
            "b0": "nvidia/segformer-b0-finetuned-ade-512-512",
            "b1": "nvidia/segformer-b1-finetuned-ade-512-512",
            "b2": "nvidia/segformer-b2-finetuned-ade-512-512",
        }
        model_id = model_map[backbone_name.lower()]

        if pretrained_backbone:
            try:
                self.model = SegformerForSemanticSegmentation.from_pretrained(
                    model_id,
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise RuntimeError(
                    f"Cannot initialise pretrained {model_id}. Check the local cache and "
                    "training dependencies. Random initialisation was not requested."
                ) from exc
        else:
            cfg = SegformerConfig.from_pretrained(model_id)
            cfg.num_labels = num_classes
            self.model = SegformerForSemanticSegmentation(cfg)

    def forward(self, x: torch.Tensor):
        outputs = self.model(pixel_values=x)
        logits = outputs.logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(
                logits, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return {"out": logits}

    @staticmethod
    def _convert_legacy_transformers_keys(state_dict):
        """Convert Transformers 4 SegFormer checkpoint keys to the Transformers 5 layout."""
        if not any(
            "segformer.encoder." in key or "decode_head.linear_c." in key
            for key in state_dict
        ):
            return state_dict

        converted = OrderedDict()
        for key, value in state_dict.items():
            new_key = key
            replacements = [
                (r"segformer\.encoder\.patch_embeddings\.(\d+)\.proj\.", r"segformer.stages.\1.patch_embeddings.proj."),
                (r"segformer\.encoder\.patch_embeddings\.(\d+)\.layer_norm\.", r"segformer.stages.\1.patch_embeddings.layer_norm."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.layer_norm_1\.", r"segformer.stages.\1.blocks.\2.layernorm_before."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.attention\.self\.query\.", r"segformer.stages.\1.blocks.\2.attention.q_proj."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.attention\.self\.key\.", r"segformer.stages.\1.blocks.\2.attention.k_proj."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.attention\.self\.value\.", r"segformer.stages.\1.blocks.\2.attention.v_proj."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.attention\.output\.dense\.", r"segformer.stages.\1.blocks.\2.attention.o_proj."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.attention\.self\.sr\.", r"segformer.stages.\1.blocks.\2.attention.sequence_reduction.sequence_reduction."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.attention\.self\.layer_norm\.", r"segformer.stages.\1.blocks.\2.attention.sequence_reduction.layer_norm."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.layer_norm_2\.", r"segformer.stages.\1.blocks.\2.layernorm_after."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.mlp\.dense1\.", r"segformer.stages.\1.blocks.\2.mlp.fc1."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.mlp\.dwconv\.dwconv\.", r"segformer.stages.\1.blocks.\2.mlp.dwconv.dwconv."),
                (r"segformer\.encoder\.block\.(\d+)\.(\d+)\.mlp\.dense2\.", r"segformer.stages.\1.blocks.\2.mlp.fc2."),
                (r"segformer\.encoder\.layer_norm\.(\d+)\.", r"segformer.stages.\1.layer_norm."),
                (r"decode_head\.linear_c\.(\d+)\.proj\.", r"decode_head.linear_projections.\1.proj."),
            ]
            for pattern, repl in replacements:
                new_key = re.sub(pattern, repl, new_key)
            converted[new_key] = value
        return converted

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        # Native Transformers 4 checkpoints already match a Transformers 4 model.
        if any(k.startswith("model.segformer.stages.") for k in self.state_dict()):
            state_dict = self._convert_legacy_transformers_keys(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def _pick_group_count(channels: int, max_groups: int = 32) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _replace_bn_with_gn(module: nn.Module, gn_groups: int = 32) -> int:
    """
    将模型中的 BatchNorm2d 替换为 GroupNorm，提升 BS=1 时稳定性。
    """
    replaced = 0
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            groups = _pick_group_count(child.num_features, max_groups=gn_groups)
            gn = nn.GroupNorm(
                num_groups=groups,
                num_channels=child.num_features,
                eps=child.eps,
                affine=True,
            )
            if child.affine:
                with torch.no_grad():
                    gn.weight.copy_(child.weight.data)
                    gn.bias.copy_(child.bias.data)
            setattr(module, name, gn)
            replaced += 1
        else:
            replaced += _replace_bn_with_gn(child, gn_groups=gn_groups)
    return replaced


class MixStyle2D(nn.Module):
    """
    轻量 MixStyle：
    训练阶段随机混合 batch 内样本的通道均值/方差，增强域泛化能力。
    """

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = float(p)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.beta = torch.distributions.Beta(self.alpha, self.alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or torch.rand(1).item() > self.p or x.size(0) < 2:
            return x
        b = x.size(0)
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
        sig = (var + self.eps).sqrt()
        x_norm = (x - mu) / sig

        perm = torch.randperm(b, device=x.device)
        mu2, sig2 = mu[perm], sig[perm]
        lmda = self.beta.sample((b, 1, 1, 1)).to(x.device).type_as(x)
        mu_mix = lmda * mu + (1.0 - lmda) * mu2
        sig_mix = lmda * sig + (1.0 - lmda) * sig2
        return x_norm * sig_mix + mu_mix


class ECAModule(nn.Module):
    """
    Efficient Channel Attention (ECA):
    - 无降维，仅通过 1D 卷积建模通道间局部交互。
    """

    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        k = max(3, int(k_size))
        if k % 2 == 0:
            k += 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)  # [B, C, 1, 1]
        y = y.squeeze(-1).transpose(1, 2)  # [B, 1, C]
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.transpose(1, 2).unsqueeze(-1)  # [B, C, 1, 1]
        return x * y


def _inject_after_layer(module: nn.Module, layer_name: str, p: float, alpha: float) -> int:
    layer = getattr(module, layer_name, None)
    if layer is None or not isinstance(layer, nn.Module):
        return 0
    setattr(module, layer_name, nn.Sequential(layer, MixStyle2D(p=p, alpha=alpha)))
    return 1


def _attach_mixstyle(model: nn.Module, p: float, alpha: float) -> int:
    """
    尝试在 DeepLabV3+ 浅层 backbone 后注入 MixStyle（layer1/layer2）。
    兼容 smp 与 torchvision 两种构造路径。
    """
    candidates = []
    if hasattr(model, "encoder"):
        candidates.append(model.encoder)
    if hasattr(model, "backbone"):
        candidates.append(model.backbone)
        body = getattr(model.backbone, "body", None)
        if body is not None:
            candidates.append(body)

    attached = 0
    seen = set()
    for cand in candidates:
        if cand is None:
            continue
        cid = id(cand)
        if cid in seen:
            continue
        seen.add(cid)
        attached += _inject_after_layer(cand, "layer1", p=p, alpha=alpha)
        attached += _inject_after_layer(cand, "layer2", p=p, alpha=alpha)
    return attached

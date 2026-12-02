from typing import Dict

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model


class DINOv2DeepfakeDetector(nn.Module):
    def __init__(
        self,
        pretrained: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        backbone = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vitb14",
            pretrained=pretrained,
            skip_validation=True,
        )

        for param in backbone.parameters():
            param.requires_grad = False

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["qkv", "proj"],
            bias="none",
        )
        self.backbone = get_peft_model(backbone, lora_config)

        for module in self.backbone.modules():
            if isinstance(module, nn.LayerNorm):
                for param in module.parameters():
                    param.requires_grad = True

        self.head = nn.Sequential(
            nn.LayerNorm(1536),
            nn.Dropout(0.25),
            nn.Linear(1536, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )
        self._is_merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._is_merged:
            feats = self.backbone.forward_features(x)
        else:
            feats = self.backbone.base_model.model.forward_features(x)

        cls_token = feats["x_norm_clstoken"]
        patch_mean = feats["x_norm_patchtokens"].mean(dim=1)
        fused = torch.cat([cls_token, patch_mean], dim=-1)
        logits = self.head(fused).squeeze(-1)
        return logits

    def merge_for_export(self) -> None:
        if not self._is_merged:
            self.backbone = self.backbone.merge_and_unload()
            self._is_merged = True

    def parameter_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = total - trainable
        lora_params = sum(
            p.numel() for n, p in self.backbone.named_parameters() if "lora_" in n and p.requires_grad
        )
        ln_params = sum(
            p.numel()
            for m in self.backbone.modules()
            if isinstance(m, nn.LayerNorm)
            for p in m.parameters()
            if p.requires_grad
        )
        head_params = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        lora_modules = sum(1 for n, _ in self.backbone.named_modules() if n.endswith("lora_A"))
        return {
            "total": total,
            "trainable": trainable,
            "frozen": frozen,
            "lora": lora_params,
            "layernorm": ln_params,
            "head": head_params,
            "lora_modules": lora_modules,
        }

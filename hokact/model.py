"""HOKA-CT visual backbone, query-based global branch, organ feature extractor, and two-stage models."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
import torchvision.models.video as video_models
from torch import nn
from transformers import AutoConfig, AutoModel

from .taxonomy import ORGAN_PATHOLOGIES, ORGANS


def _build_torchvision_r3d18(pretrained: bool = True) -> nn.Module:
    weights = video_models.R3D_18_Weights.KINETICS400_V1 if pretrained else None
    model = video_models.r3d_18(weights=weights)
    old_conv = model.stem[0]
    new_conv = nn.Conv3d(
        1,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=False,
    )
    with torch.no_grad():
        if old_conv.weight.shape[1] == 3:
            new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        else:
            new_conv.weight.copy_(old_conv.weight)
    model.stem[0] = new_conv
    return model


class R3D18Backbone(nn.Module):
    """3D ResNet-18 CT visual backbone producing spatial feature maps and pooled descriptors."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        base = _build_torchvision_r3d18(pretrained=pretrained)
        self.stem = base.stem
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.out_dim = int(base.fc.in_features)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        feature_map = x
        pooled = self.avgpool(x).flatten(1)
        return pooled, feature_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled, _ = self.forward_features(x)
        return pooled


class GlobalQueryDecoder(nn.Module):
    """Lightweight query-based global branch aggregating whole-scan 3D features."""

    def __init__(
        self,
        feature_dim: int = 512,
        num_queries: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_queries = int(num_queries)
        self.query_tokens = nn.Parameter(torch.randn(self.num_queries, feature_dim) * 0.02)
        self.token_norm = nn.LayerNorm(feature_dim)
        self.query_norm = nn.LayerNorm(feature_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=feature_dim, num_heads=num_heads, batch_first=True
        )
        hidden_dim = int(feature_dim * mlp_ratio)
        self.fuse = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim),
        )
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        bsz, _, _, _, _ = feature_map.shape
        tokens = feature_map.flatten(2).transpose(1, 2)
        tokens = self.token_norm(tokens)
        queries = self.query_tokens.unsqueeze(0).expand(bsz, -1, -1)
        queries = self.query_norm(queries)
        decoded, _ = self.cross_attn(queries, tokens, tokens, need_weights=False)
        context = decoded.mean(dim=1)
        return context + self.scale * self.fuse(context)


class OrganFeatureExtractor(nn.Module):
    """Mask-guided cross-attention pooling for organ-conditioned visual representations."""

    def __init__(
        self,
        num_organs: int = 4,
        feature_dim: int = 512,
        query_dim: int = 512,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.num_organs = int(num_organs)
        self.feature_dim = int(feature_dim)
        self.query_dim = int(query_dim)
        self.input_proj = (
            nn.Linear(feature_dim, query_dim) if feature_dim != query_dim else nn.Identity()
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=query_dim, num_heads=num_heads, batch_first=True
        )
        self.query_tokens = nn.Parameter(torch.randn(num_organs, query_dim) * 0.02)
        self.out_norm = nn.LayerNorm(query_dim)

    def forward(
        self, feature_map: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, _, feat_d, feat_h, feat_w = feature_map.shape
        tokens = feature_map.flatten(2).transpose(1, 2)
        tokens = self.input_proj(tokens)
        organ_features = []
        organ_token_valid = []

        for organ_idx in range(self.num_organs):
            organ_id = organ_idx + 1
            organ_mask = (mask == organ_id).float().unsqueeze(1)
            token_mask = (
                F.adaptive_max_pool3d(organ_mask, output_size=(feat_d, feat_h, feat_w)).flatten(1)
                > 0
            )
            valid = token_mask.any(dim=1)
            safe_mask = token_mask.clone()
            if safe_mask.numel() > 0:
                safe_mask[~valid, 0] = True
            safe_tokens = tokens.clone()
            if (~valid).any():
                safe_tokens[~valid] = 0.0
            query = self.query_tokens[organ_idx].view(1, 1, -1).expand(bsz, 1, -1)
            pooled, _ = self.attn(query, safe_tokens, safe_tokens, key_padding_mask=~safe_mask)
            pooled = self.out_norm(pooled.squeeze(1))
            pooled[~valid] = 0.0
            organ_features.append(pooled)
            organ_token_valid.append(valid)

        features = torch.stack(organ_features, dim=1)
        valid_mask = torch.stack(organ_token_valid, dim=1)
        return features, valid_mask


def symmetric_contrastive_loss(similarity: torch.Tensor) -> torch.Tensor:
    """Bidirectional global CT-report contrastive loss (Eq. 7)."""
    targets = torch.arange(similarity.size(0), device=similarity.device, dtype=torch.long)
    loss_i = F.cross_entropy(similarity, targets)
    loss_t = F.cross_entropy(similarity.t(), targets)
    return (loss_i + loss_t) / 2.0


class HOKACTStage1Model(nn.Module):
    """Stage 1 HOKA-CT model for global disease and organ-hierarchical visual supervision."""

    def __init__(
        self,
        num_classes: int,
        use_organ_branch: bool = True,
        organ_query_dim: int = 512,
        organ_attn_heads: int = 4,
        pretrained_backbone: bool = True,
        use_global_query_decoder: bool = True,
        global_query_count: int = 4,
        global_query_heads: int = 4,
    ) -> None:
        super().__init__()
        self.backbone = R3D18Backbone(pretrained=pretrained_backbone)
        self.use_global_query_decoder = bool(use_global_query_decoder)
        self.global_query_decoder = (
            GlobalQueryDecoder(
                feature_dim=self.backbone.out_dim,
                num_queries=global_query_count,
                num_heads=global_query_heads,
            )
            if self.use_global_query_decoder
            else None
        )
        self.num_classes = int(num_classes)
        self.global_query_classifier = nn.Linear(self.backbone.out_dim, self.num_classes)
        self.voxel_classifier = nn.Linear(self.backbone.out_dim, self.num_classes)
        self.use_organ_branch = bool(use_organ_branch)
        if self.use_organ_branch:
            self.organ_extractor = OrganFeatureExtractor(
                num_organs=len(ORGANS),
                feature_dim=self.backbone.out_dim,
                query_dim=organ_query_dim,
                num_heads=organ_attn_heads,
            )
            self.organ_aux_heads = nn.ModuleDict(
                {
                    organ: nn.Linear(organ_query_dim, len(ORGAN_PATHOLOGIES[organ]))
                    for organ in ORGANS
                }
            )
        else:
            self.organ_extractor = None
            self.organ_aux_heads = None

    def forward(self, image: torch.Tensor, mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        pooled, feature_map = self.backbone.forward_features(image)
        global_features = (
            self.global_query_decoder(feature_map)
            if self.global_query_decoder is not None
            else pooled
        )
        global_logits = self.global_query_classifier(global_features)
        global_probs = torch.sigmoid(global_logits)
        outputs: Dict[str, torch.Tensor] = {
            "feature_map": feature_map,
            "global_logits": global_logits,
            "global_probs": global_probs,
        }
        if (
            self.use_organ_branch
            and self.organ_extractor is not None
            and self.organ_aux_heads is not None
        ):
            organ_features, token_valid = self.organ_extractor(feature_map, mask)
            outputs["organ_features"] = organ_features
            outputs["organ_token_valid"] = token_valid
            outputs["organ_aux_logits_by_organ"] = {
                organ: self.organ_aux_heads[organ](organ_features[:, organ_idx])
                for organ_idx, organ in enumerate(ORGANS)
            }
        return outputs


class HOKACTStage2Model(nn.Module):
    """Stage 2 HOKA-CT model for global and organ-hierarchical CT-report alignment."""

    def __init__(
        self,
        text_model_name: str,
        latent_dim: int = 768,
        use_organ_contrast: bool = True,
        organ_query_dim: int = 512,
        organ_attn_heads: int = 4,
        pretrained_backbone: bool = True,
        use_global_query_decoder: bool = True,
        global_query_count: int = 4,
        global_query_heads: int = 4,
        load_text_weights: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = R3D18Backbone(pretrained=pretrained_backbone)
        self.use_global_query_decoder = bool(use_global_query_decoder)
        self.global_query_decoder = (
            GlobalQueryDecoder(
                feature_dim=self.backbone.out_dim,
                num_queries=global_query_count,
                num_heads=global_query_heads,
            )
            if self.use_global_query_decoder
            else None
        )
        config = AutoConfig.from_pretrained(text_model_name, trust_remote_code=True)
        config.add_type_embeddings = True
        if load_text_weights:
            self.text_encoder = AutoModel.from_pretrained(
                text_model_name, config=config, trust_remote_code=True
            )
        else:
            self.text_encoder = AutoModel.from_config(config, trust_remote_code=True)
        text_hidden = int(self.text_encoder.config.hidden_size)
        self.text_proj = nn.Linear(text_hidden, latent_dim, bias=False)
        self.image_proj = nn.Linear(self.backbone.out_dim, latent_dim, bias=False)
        self.use_organ_contrast = bool(use_organ_contrast)
        self.organ_extractor = OrganFeatureExtractor(
            num_organs=len(ORGANS),
            feature_dim=self.backbone.out_dim,
            query_dim=organ_query_dim,
            num_heads=organ_attn_heads,
        )
        self.organ_image_proj = nn.Linear(organ_query_dim, latent_dim, bias=False)

    def encode_text(self, text_inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        encoded = self.text_encoder(**text_inputs).last_hidden_state[:, 0, :]
        return self.text_proj(encoded)

    def encode_image(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pooled, feature_map = self.backbone.forward_features(image)
        if self.global_query_decoder is not None:
            pooled = self.global_query_decoder(feature_map)
        return self.image_proj(pooled), feature_map

    def encode_organs(
        self, feature_map: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        organ_features, organ_token_valid = self.organ_extractor(feature_map, mask)
        return self.organ_image_proj(organ_features), organ_token_valid

    def forward(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        text_inputs: Dict[str, torch.Tensor],
        organ_text_inputs: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ) -> Dict[str, torch.Tensor]:
        global_image_latents, feature_map = self.encode_image(image)
        global_text_latents = self.encode_text(text_inputs)
        outputs: Dict[str, torch.Tensor] = {
            "global_image_latents": global_image_latents,
            "global_text_latents": global_text_latents,
            "global_similarity": global_image_latents @ global_text_latents.t(),
            "feature_map": feature_map,
        }

        organ_features, organ_token_valid = self.organ_extractor(feature_map, mask)
        organ_image_latents = self.organ_image_proj(organ_features)

        outputs["organ_features"] = organ_features
        outputs["organ_token_valid"] = organ_token_valid
        outputs["organ_image_latents"] = organ_image_latents

        if self.use_organ_contrast and organ_text_inputs is not None:
            organ_text_latents = [
                self.encode_text(organ_text_inputs[organ_name]) for organ_name in ORGANS
            ]
            outputs["organ_text_latents"] = torch.stack(organ_text_latents, dim=1)
        return outputs

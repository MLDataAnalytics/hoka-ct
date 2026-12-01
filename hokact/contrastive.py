"""Stage 2 organ-hierarchical soft-target alignment and optimizer setup (Sec. III-D, Eqs. 8-13)."""

import argparse
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from .model import HOKACTStage2Model
from .taxonomy import ORGAN_PATHOLOGIES, ORGAN_PATHOLOGY_INDICES, ORGANS


def build_optimizer(model: HOKACTStage2Model, args: argparse.Namespace) -> torch.optim.Optimizer:
    backbone_params: List[torch.nn.Parameter] = []
    text_params: List[torch.nn.Parameter] = []
    other_params: List[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(param)
        elif name.startswith("text_encoder."):
            text_params.append(param)
        else:
            other_params.append(param)

    param_groups = []
    if text_params:
        param_groups.append({"params": text_params, "lr": args.text_lr})
    if other_params:
        param_groups.append({"params": other_params, "lr": args.proj_lr})
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.backbone_lr})
    return torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)


def directional_weighted_ce(logits: torch.Tensor, target_weights: torch.Tensor) -> torch.Tensor:
    """Directional weighted cross-entropy H(S, A) (Eq. 11)."""
    log_probs = F.log_softmax(logits, dim=-1)
    return -(target_weights * log_probs).sum(dim=-1).mean()


def _binary_jaccard(x: torch.Tensor) -> torch.Tensor:
    x = (x > 0.5).float()
    inter = x @ x.t()
    card = x.sum(dim=1, keepdim=True)
    union = card + card.t() - inter
    sim = torch.where(union > 0, inter / union.clamp(min=1e-6), torch.zeros_like(inter))
    sim.fill_diagonal_(0.0)
    return sim


def _positive_same(x: torch.Tensor) -> torch.Tensor:
    x = (x > 0.5).float()
    sim = (x @ x.t() > 0).float()
    sim.fill_diagonal_(0.0)
    return sim


def _category_match(ids: torch.Tensor) -> torch.Tensor:
    valid = ids >= 0
    matches = ((ids[:, None] == ids[None, :]) & valid[:, None] & valid[None, :]).float()
    matches.fill_diagonal_(0.0)
    return matches


def _encode_categories(values: List[List[str]], device: torch.device) -> torch.Tensor:
    mapping: Dict[str, int] = {}
    rows: List[List[int]] = []
    for row in values:
        enc_row = []
        for raw in row:
            value = str(raw or "unknown").strip().lower()
            if value in {"", "unknown", "none", "nan", "-1"}:
                enc_row.append(-1)
                continue
            if value not in mapping:
                mapping[value] = len(mapping)
            enc_row.append(mapping[value])
        rows.append(enc_row)
    return torch.tensor(rows, dtype=torch.long, device=device)


def build_batch_semantics(
    accession_roots: List[str], labels: torch.Tensor, hierarchy: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    device = labels.device
    organ_concepts: Dict[str, List[List[float]]] = {organ: [] for organ in ORGANS}
    organ_abn: List[List[float]] = []
    loc_values: List[List[str]] = []
    attr_values: List[List[str]] = []

    for row_idx, accession_root in enumerate(accession_roots):
        rec = hierarchy.get(str(accession_root), {}) or {}
        organs_rec = rec.get("organs", {}) if isinstance(rec, dict) else {}
        row_abn: List[float] = []
        row_loc: List[str] = []
        row_attr: List[str] = []
        for organ in ORGANS:
            idxs = list(ORGAN_PATHOLOGY_INDICES[organ])
            names = list(ORGAN_PATHOLOGIES[organ])
            organ_rec = organs_rec.get(organ, {}) if isinstance(organs_rec, dict) else {}
            concept_vals: List[float] = []
            concept_rec = organ_rec.get("concept", {}) if isinstance(organ_rec, dict) else {}
            for name, idx in zip(names, idxs):
                value = concept_rec.get(name, None) if isinstance(concept_rec, dict) else None
                if value is None or float(value) < 0:
                    value = float(labels[row_idx, idx].detach().item() > 0.5)
                concept_vals.append(1.0 if float(value) > 0.5 else 0.0)
            organ_concepts[organ].append(concept_vals)
            abn_value = organ_rec.get("abn", None) if isinstance(organ_rec, dict) else None
            if abn_value is None or float(abn_value) < 0:
                abn_value = 1.0 if any(concept_vals) else 0.0
            row_abn.append(1.0 if float(abn_value) > 0.5 else 0.0)
            row_loc.append(
                str(organ_rec.get("loc", "unknown")) if isinstance(organ_rec, dict) else "unknown"
            )
            row_attr.append(
                str(organ_rec.get("attr_severity", "unknown"))
                if isinstance(organ_rec, dict)
                else "unknown"
            )
        organ_abn.append(row_abn)
        loc_values.append(row_loc)
        attr_values.append(row_attr)

    return {
        "organ_concepts": {
            organ: torch.tensor(values, dtype=torch.float32, device=device)
            for organ, values in organ_concepts.items()
        },
        "organ_abn": torch.tensor(organ_abn, dtype=torch.float32, device=device),
        "loc_ids": _encode_categories(loc_values, device=device),
        "attr_ids": _encode_categories(attr_values, device=device),
    }


def structured_organ_targets(
    semantics: Dict[str, Any],
    organ_name: str,
    organ_idx: int,
    valid_ids: torch.Tensor,
    weights: Dict[str, float],
) -> torch.Tensor:
    """Construct symmetric organ soft-target matrix T^o (Eqs. 9-10)."""
    concepts = semantics["organ_concepts"][organ_name][valid_ids]
    abn = semantics["organ_abn"][valid_ids, organ_idx]
    concept_sim = _binary_jaccard(concepts)
    abn_sim = _positive_same(abn[:, None])
    loc_sim = _category_match(semantics["loc_ids"][valid_ids, organ_idx])
    attr_sim = _category_match(semantics["attr_ids"][valid_ids, organ_idx])
    sim = (
        float(weights["abn"]) * abn_sim
        + float(weights["concept"]) * concept_sim
        + float(weights["loc"]) * loc_sim
        + float(weights["attr"]) * attr_sim
    )
    sim.fill_diagonal_(0.0)
    return torch.eye(sim.size(0), device=sim.device) * float(weights["diag"]) + sim


def per_organ_soft_alignment_loss(
    image_feats: torch.Tensor,
    text_feats: torch.Tensor,
    valid_mask: torch.Tensor,
    semantics: Dict[str, Any],
    temperature: float,
    weights: Dict[str, float],
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute symmetrized organ-level soft-target alignment loss across valid organs (Eqs. 8, 12-13)."""
    device = image_feats.device
    losses = []
    metrics: Dict[str, torch.Tensor] = {}
    for organ_idx, organ_name in enumerate(ORGANS):
        valid = valid_mask[:, organ_idx]
        valid_ids = torch.where(valid)[0]
        if len(valid_ids) < 2:
            metrics[f"{organ_name}_loss"] = torch.tensor(0.0, device=device)
            continue
        img = F.normalize(image_feats[valid_ids, organ_idx], dim=-1)
        txt = F.normalize(text_feats[valid_ids, organ_idx], dim=-1)
        sim = img @ txt.t() / max(float(temperature), 1e-6)
        targets = structured_organ_targets(
            semantics,
            organ_name,
            organ_idx,
            valid_ids,
            weights,
        )
        loss = (
            directional_weighted_ce(sim, targets) + directional_weighted_ce(sim.t(), targets.t())
        ) / 2.0
        losses.append(loss)
        metrics[f"{organ_name}_loss"] = loss
    if not losses:
        return torch.tensor(0.0, device=device), metrics
    return torch.stack(losses).mean(), metrics

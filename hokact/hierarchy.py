"""Stage 1 four-field organ-hierarchical visual supervision (Sec. III-C, Eqs. 1-5)."""

import argparse
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .model import HOKACTStage1Model
from .taxonomy import ORGAN_PATHOLOGIES, ORGAN_PATHOLOGY_INDICES, ORGANS

IGNORE_INDEX = -100


def _clean_category(value: Any) -> str:
    text = str(value or "unknown").strip().lower()
    if text in {"", "unknown", "none", "nan", "-1"}:
        return ""
    return text


def build_vocab(hierarchy: Dict[str, Dict[str, Any]], key: str) -> Dict[str, Dict[str, int]]:
    vocabs: Dict[str, Dict[str, int]] = {organ: {} for organ in ORGANS}
    for rec in hierarchy.values():
        organs_rec = rec.get("organs", {}) if isinstance(rec, dict) else {}
        for organ in ORGANS:
            organ_rec = organs_rec.get(organ, {}) if isinstance(organs_rec, dict) else {}
            value = _clean_category(
                organ_rec.get(key, "unknown") if isinstance(organ_rec, dict) else "unknown"
            )
            if value and value not in vocabs[organ]:
                vocabs[organ][value] = len(vocabs[organ])
    for organ in ORGANS:
        if not vocabs[organ]:
            vocabs[organ]["present"] = 0
    return vocabs


def attach_hierarchy_heads(
    model: HOKACTStage1Model,
    loc_vocab: Dict[str, Dict[str, int]],
    attr_vocab: Dict[str, Dict[str, int]],
    dim: int,
) -> None:
    model.hier_abn_heads = nn.ModuleDict({organ: nn.Linear(dim, 1) for organ in ORGANS})
    model.hier_loc_heads = nn.ModuleDict(
        {organ: nn.Linear(dim, len(loc_vocab[organ])) for organ in ORGANS}
    )
    model.hier_attr_heads = nn.ModuleDict(
        {organ: nn.Linear(dim, len(attr_vocab[organ])) for organ in ORGANS}
    )


def build_hierarchy_targets(
    accession_roots: List[str],
    labels: torch.Tensor,
    hierarchy: Dict[str, Dict[str, Any]],
    loc_vocab: Dict[str, Dict[str, int]],
    attr_vocab: Dict[str, Dict[str, int]],
) -> Dict[str, Any]:
    device = labels.device
    bsz = labels.size(0)
    abn = torch.zeros((bsz, len(ORGANS)), dtype=torch.float32, device=device)
    loc = torch.full((bsz, len(ORGANS)), IGNORE_INDEX, dtype=torch.long, device=device)
    attr = torch.full((bsz, len(ORGANS)), IGNORE_INDEX, dtype=torch.long, device=device)
    concept_by_organ: Dict[str, torch.Tensor] = {}

    for organ in ORGANS:
        idxs = torch.as_tensor(ORGAN_PATHOLOGY_INDICES[organ], device=device, dtype=torch.long)
        concept_by_organ[organ] = labels.index_select(1, idxs).clone()

    for row_idx, accession_root in enumerate(accession_roots):
        rec = hierarchy.get(str(accession_root), {}) or {}
        organs_rec = rec.get("organs", {}) if isinstance(rec, dict) else {}
        for organ_idx, organ in enumerate(ORGANS):
            organ_rec = organs_rec.get(organ, {}) if isinstance(organs_rec, dict) else {}
            names = list(ORGAN_PATHOLOGIES[organ])
            idxs = list(ORGAN_PATHOLOGY_INDICES[organ])
            concept_rec = organ_rec.get("concept", {}) if isinstance(organ_rec, dict) else {}
            concept_vals: List[float] = []
            for local_col, (name, global_idx) in enumerate(zip(names, idxs)):
                value = concept_rec.get(name, None) if isinstance(concept_rec, dict) else None
                if value is None or float(value) < 0:
                    value = float(labels[row_idx, global_idx].detach().item() > 0.5)
                value = 1.0 if float(value) > 0.5 else 0.0
                concept_by_organ[organ][row_idx, local_col] = value
                concept_vals.append(value)
            abn_value = organ_rec.get("abn", None) if isinstance(organ_rec, dict) else None
            if abn_value is None or float(abn_value) < 0:
                abn_value = 1.0 if any(concept_vals) else 0.0
            abn[row_idx, organ_idx] = 1.0 if float(abn_value) > 0.5 else 0.0
            loc_value = _clean_category(
                organ_rec.get("loc", "unknown") if isinstance(organ_rec, dict) else "unknown"
            )
            attr_value = _clean_category(
                organ_rec.get("attr_severity", "unknown")
                if isinstance(organ_rec, dict)
                else "unknown"
            )
            if loc_value in loc_vocab[organ]:
                loc[row_idx, organ_idx] = loc_vocab[organ][loc_value]
            if attr_value in attr_vocab[organ]:
                attr[row_idx, organ_idx] = attr_vocab[organ][attr_value]
    return {"concept": concept_by_organ, "abn": abn, "loc": loc, "attr": attr}


def masked_bce_logits(
    logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    if not valid.any():
        return logits.new_tensor(0.0)
    elem = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    while valid.dim() < elem.dim():
        valid = valid.unsqueeze(-1)
    return (elem * valid.float()).sum() / valid.float().sum().clamp(min=1.0)


def masked_ce(logits: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    active = valid & (targets != IGNORE_INDEX)
    if not active.any():
        return logits.new_tensor(0.0)
    return F.cross_entropy(logits[active], targets[active])


def compute_stage1_hier_loss(
    model: HOKACTStage1Model,
    outputs: Dict[str, Any],
    labels: torch.Tensor,
    organ_valid_mask: torch.Tensor,
    targets: Dict[str, Any],
    args: argparse.Namespace,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    full_probs = outputs["global_probs"].clamp(1e-6, 1.0 - 1e-6)
    main_loss = F.binary_cross_entropy(full_probs, labels)
    concept_loss = labels.new_tensor(0.0)
    abn_loss = labels.new_tensor(0.0)
    loc_loss = labels.new_tensor(0.0)
    attr_loss = labels.new_tensor(0.0)

    if "organ_aux_logits_by_organ" in outputs and "organ_features" in outputs:
        valid = organ_valid_mask & outputs["organ_token_valid"]
        concept_losses = []
        abn_losses = []
        loc_losses = []
        attr_losses = []
        for organ_idx, organ in enumerate(ORGANS):
            organ_valid = valid[:, organ_idx]
            if not organ_valid.any():
                continue
            concept_logits = outputs["organ_aux_logits_by_organ"][organ]
            concept_losses.append(
                masked_bce_logits(concept_logits, targets["concept"][organ], organ_valid)
            )
            organ_feat = outputs["organ_features"][:, organ_idx]
            abn_losses.append(
                masked_bce_logits(
                    model.hier_abn_heads[organ](organ_feat).squeeze(-1),
                    targets["abn"][:, organ_idx],
                    organ_valid,
                )
            )
            loc_losses.append(
                masked_ce(
                    model.hier_loc_heads[organ](organ_feat),
                    targets["loc"][:, organ_idx],
                    organ_valid,
                )
            )
            attr_losses.append(
                masked_ce(
                    model.hier_attr_heads[organ](organ_feat),
                    targets["attr"][:, organ_idx],
                    organ_valid,
                )
            )
        if concept_losses:
            concept_loss = torch.stack(concept_losses).mean()
        if abn_losses:
            abn_loss = torch.stack(abn_losses).mean()
        if loc_losses:
            loc_loss = torch.stack(loc_losses).mean()
        if attr_losses:
            attr_loss = torch.stack(attr_losses).mean()

    hier_loss = (
        float(args.stage1_hier_concept) * concept_loss
        + float(args.stage1_hier_abn) * abn_loss
        + float(args.stage1_hier_loc) * loc_loss
        + float(args.stage1_hier_attr) * attr_loss
    )
    total = main_loss + float(args.lambda_hier_aux) * hier_loss
    return total, {
        "main_loss": float(main_loss.detach().cpu().item()),
        "concept_loss": float(concept_loss.detach().cpu().item()),
        "abn_loss": float(abn_loss.detach().cpu().item()),
        "loc_loss": float(loc_loss.detach().cpu().item()),
        "attr_loss": float(attr_loss.detach().cpu().item()),
        "hier_loss": float(hier_loss.detach().cpu().item()),
    }

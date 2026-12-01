"""Two-stage HOKA-CT pretraining CLI: Stage 1 visual supervision and Stage 2 structured alignment."""

import argparse
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torchvision.models.video import R3D_18_Weights
from transformers import AutoTokenizer

from .checkpoints import export_checkpoint, load_bundle, save_checkpoint, state_from
from .contrastive import (
    build_batch_semantics,
    build_optimizer,
    per_organ_soft_alignment_loss,
)
from .data import VolumeDataset, loader
from .evaluate import (
    add_eval_prompt,
    autocast,
    device_for,
    metrics,
    predict,
    tokens,
)
from .hierarchy import (
    attach_hierarchy_heads,
    build_hierarchy_targets,
    build_vocab,
    compute_stage1_hier_loss,
)
from .model import HOKACTStage1Model, HOKACTStage2Model, symmetric_contrastive_loss
from .prepare import save_json
from .taxonomy import ORGANS, PATHOLOGIES_18

HYPERPARAMETERS = SimpleNamespace(
    lambda_hier_aux=0.05,
    stage1_hier_concept=1.0,
    stage1_hier_abn=1.0,
    stage1_hier_loc=1.0,
    stage1_hier_attr=1.0,
    text_lr=1e-5,
    proj_lr=1e-4,
    backbone_lr=1e-6,
    weight_decay=1e-4,
)

# Field weights in Eq. (10): T^o = I + alpha*S_a + beta*S_c + gamma*S_l + sigma*S_h
SOFT_TARGET_WEIGHTS = dict(diag=1.0, abn=0.8, concept=0.8, loc=0.20, attr=0.15)


def fp32(value):
    if isinstance(value, dict):
        return {k: fp32(v) for k, v in value.items()}
    return value.float() if torch.is_tensor(value) and value.is_floating_point() else value


def build_model(a, vocab):
    if a.stage == 1:
        model = HOKACTStage1Model(
            len(PATHOLOGIES_18), pretrained_backbone=False, use_global_query_decoder=True
        )
        state = (
            torch.load(a.r3d_weights, map_location="cpu", weights_only=True)
            if a.r3d_weights
            else R3D_18_Weights.KINETICS400_V1.get_state_dict(progress=True, check_hash=True)
        )
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        state["stem.0.weight"] = state["stem.0.weight"].mean(1, keepdim=True)
        model.backbone.load_state_dict(state, strict=True)
        attach_hierarchy_heads(model, vocab["loc_vocab"], vocab["attr_vocab"], 512)
    else:
        model = HOKACTStage2Model(
            a.text_model, pretrained_backbone=False, use_global_query_decoder=True
        )
        bundle = load_bundle(a.stage1_checkpoint, a.trusted_checkpoint)
        state = state_from(bundle)
        for name in ("backbone", "global_query_decoder", "organ_extractor"):
            prefix = name + "."
            getattr(model, name).load_state_dict(
                {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}, strict=True
            )
        model.backbone.requires_grad_(False)
    return model


def loss_groups(model, stage, batch, device, tokenizer, hierarchy, vocab, encoder_pack):
    images = batch["image"]
    masks = batch["mask"].to(device, dtype=torch.long)
    labels = batch["labels"].to(device)
    valid = batch["organ_valid_mask"].to(device)
    roots = batch["accession_root"]
    if stage == 1:
        with autocast(device):
            outputs = model(images.to(device), masks)
        targets = build_hierarchy_targets(
            roots, labels, hierarchy, vocab["loc_vocab"], vocab["attr_vocab"]
        )
        loss, _ = compute_stage1_hier_loss(
            model, fp32(outputs), labels, valid, targets, HYPERPARAMETERS
        )
        yield loss
        return

    for start in range(0, len(images), encoder_pack):
        with torch.no_grad(), autocast(device):
            _, features = model.backbone.forward_features(
                images[start : start + encoder_pack].to(device)
            )
        for offset in range(0, len(features), 4):
            group = slice(start + offset, start + offset + 4)
            fmap = features[offset : offset + 4]
            with autocast(device):
                image = model.image_proj(model.global_query_decoder(fmap))
                organs, present = model.organ_extractor(fmap, masks[group])
                regional = model.organ_image_proj(organs)
                text = model.encode_text(tokens(tokenizer, batch["text"][group], device))
                similarity = image @ text.T
                region_text = torch.stack(
                    [
                        model.encode_text(tokens(tokenizer, batch["organ_texts"][o][group], device))
                        for o in ORGANS
                    ],
                    dim=1,
                )
            semantics = build_batch_semantics(roots[group], labels[group], hierarchy)
            local, _ = per_organ_soft_alignment_loss(
                regional.float(),
                region_text.float(),
                valid[group] & present,
                semantics,
                0.07,
                SOFT_TARGET_WEIGHTS,
            )
            yield symmetric_contrastive_loss(similarity.float()) + 0.1 * local


def train(a):
    if a.out.exists() and any(a.out.iterdir()):
        raise ValueError("Choose an empty output directory for this training stage.")
    if a.stage == 2 and not (a.text_model and a.stage1_checkpoint):
        raise ValueError("Stage 2 requires --text-model and --stage1-checkpoint.")
    epochs = a.epochs if a.epochs is not None else (7 if a.stage == 1 else 5)
    batch = a.batch_size or {1: 112, 2: 288}[a.stage]
    pack = a.encoder_pack or batch
    if batch < 1 or pack < 1 or (a.stage == 2 and (batch % 4 or pack % 4)):
        raise ValueError("Stage 2 batch size and encoder pack must be positive multiples of four.")
    device = device_for(a.device)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False

    train_set = VolumeDataset(a.data / "train.json", training=True, seed=a.seed)
    valid_set = VolumeDataset(a.data / "valid.json")
    hierarchy = json.loads((a.data / "hierarchy.json").read_text(encoding="utf-8"))
    if not {r["accession_root"] for r in train_set.rows} <= hierarchy.keys():
        raise ValueError("Missing training hierarchy records for one or more studies.")
    if set(hierarchy) & {r["accession_root"] for r in valid_set.rows}:
        raise ValueError("Training hierarchy overlaps with validation studies.")

    train_loader = loader(train_set, batch, True, a.workers, seed=a.seed)
    if not len(train_loader):
        raise ValueError("Training split is smaller than the configured physical batch size.")
    vocab = dict(
        loc_vocab=build_vocab(hierarchy, "loc"), attr_vocab=build_vocab(hierarchy, "attr_severity")
    )
    model = build_model(a, vocab).to(device)
    tokenizer = (
        AutoTokenizer.from_pretrained(a.text_model, trust_remote_code=True)
        if a.stage == 2
        else None
    )
    opt = (
        torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
        if a.stage == 1
        else build_optimizer(model, HYPERPARAMETERS)
    )
    a.out.mkdir(parents=True, exist_ok=True)
    history = []
    best_score, best_file = -math.inf, None

    for epoch in range(1, epochs + 1):
        model.train()
        if a.stage == 2:
            model.backbone.eval()
        train_loss, steps = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for data in train_loader:
            for loss in loss_groups(
                model, a.stage, data, device, tokenizer, hierarchy, vocab, pack
            ):
                if not torch.isfinite(loss):
                    raise FloatingPointError("Encountered non-finite training loss.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                train_loss += loss.item()
                steps += 1

        _, y, pred = predict(
            model,
            a.stage,
            valid_set,
            min(batch, 32),
            a.workers,
            device,
            tokenizer,
            prompt=a.eval_prompt,
            negative_prompt=a.negative_prompt,
            prompt_mode=a.prompt_mode,
        )
        val_auc = metrics(y, pred)["macro_auc"]
        if val_auc is None:
            raise ValueError("Validation requires at least one class with both positive and negative labels.")

        filename = f"epoch{epoch:02d}.pth"
        save_checkpoint(
            a.out / filename,
            model,
            stage=a.stage,
            epoch=epoch - 1,
            score=val_auc,
            hierarchy_meta=vocab,
        )
        if val_auc >= best_score:
            best_score, best_file = val_auc, filename
            link = a.out / "best.pth.tmp"
            link.symlink_to(filename)
            link.replace(a.out / "best.pth")

        history.append(
            dict(
                epoch=epoch,
                loss=train_loss / steps,
                val_auc=val_auc,
                optimizer_updates=steps,
            )
        )
        save_json(a.out / "history.json", history)
        print(history[-1], flush=True)

    out_name = f"stage_{a.stage}_hokact.pth"
    export_checkpoint(a.out, best_file, stage=a.stage, out_name=out_name)
    save_json(
        a.out / "selection.json",
        dict(
            stage=a.stage,
            batch_size=batch,
            seed=a.seed,
            exported_checkpoint=out_name,
            best_epoch_file=best_file,
            best_val_auc=best_score,
            eval_prompt=a.eval_prompt if a.stage == 2 else None,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--r3d-weights", type=Path)
    p.add_argument("--text-model", help="Local CXR-BERT directory")
    p.add_argument("--stage1-checkpoint", type=Path)
    p.add_argument("--trusted-checkpoint", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--encoder-pack", type=int, help="Volumes per frozen Stage 2 backbone forward")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--epochs", type=int, help="Training epochs (default: Stage 1 7 epochs, Stage 2 5 epochs)."
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    add_eval_prompt(p)
    a = p.parse_args()
    if (
        a.epochs is not None
        and a.epochs < 1
        or a.workers < 0
        or a.batch_size == 0
        or a.encoder_pack == 0
    ):
        p.error("Invalid epoch, batch size, encoder pack, or worker count.")
    train(a)


if __name__ == "__main__":
    main()

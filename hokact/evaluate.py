"""Evaluate a saved HOKA-CT checkpoint on CT-RATE diagnosis and retrieval tasks."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .checkpoints import load_bundle, state_from, strict_load
from .data import VolumeDataset, loader
from .hierarchy import attach_hierarchy_heads
from .metrics import (
    diagnosis_metrics,
    image_to_image_map,
    l2_normalize,
    report_to_image_recall,
)
from .model import HOKACTStage1Model, HOKACTStage2Model
from .prepare import save_json
from .taxonomy import DEFAULT_POSITIVE_TEMPLATE, PAIRED_DIAGNOSIS_PROMPTS, PATHOLOGIES_18


def add_eval_prompt(parser):
    parser.add_argument(
        "--eval-prompt",
        default=DEFAULT_POSITIVE_TEMPLATE,
        help="Stage 2 positive diagnostic prompt template with {d} for the abnormality name.",
    )
    parser.add_argument(
        "--negative-prompt",
        default="",
        help="Stage 2 negative prompt template (supports {d} placeholder).",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=["template", "paired"],
        default="template",
        help="Use template prompts or positive/negative pathology pairs.",
    )


def device_for(name):
    return torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else name
    )


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def tokens(tokenizer, texts, device):
    result = tokenizer(
        texts, max_length=128, padding="max_length", truncation=True, return_tensors="pt"
    )
    return {k: v.to(device) for k, v in result.items()}


def probabilities(image, text):
    logits = np.einsum("nd,cpd->ncp", image, text)
    logits -= logits.max(-1, keepdims=True)
    values = np.exp(logits)
    return values[:, :, 0] / values.sum(-1)


def metrics(labels, scores, include_threshold_metrics=False):
    return diagnosis_metrics(
        labels, scores, PATHOLOGIES_18, include_threshold_metrics=include_threshold_metrics
    )


def build_prompt_texts(prompt=DEFAULT_POSITIVE_TEMPLATE, negative_prompt="", mode="template"):
    if mode == "paired":
        return [t for d in PATHOLOGIES_18 for t in PAIRED_DIAGNOSIS_PROMPTS[d]]
    return [
        t
        for d in PATHOLOGIES_18
        for t in (
            prompt.format(d=d),
            negative_prompt.format(d=d) if "{d}" in negative_prompt else negative_prompt,
        )
    ]


@torch.inference_mode()
def predict(
    model,
    stage,
    dataset,
    batch_size,
    workers,
    device,
    tokenizer=None,
    prompt=DEFAULT_POSITIVE_TEMPLATE,
    negative_prompt="",
    prompt_mode="template",
    collect_retrieval=False,
):
    model.eval()
    features, labels, names = [], [], []
    global_texts = []
    has_reports = collect_retrieval and any(
        bool(str(r.get("text", "")).strip()) for r in dataset.rows
    )

    for batch in loader(dataset, batch_size, False, workers):
        image = batch["image"].to(device)
        with autocast(device):
            if stage == 1:
                out = model(image, batch["mask"].to(device, dtype=torch.long))["global_probs"]
            else:
                out, _ = model.encode_image(image)
                if has_reports:
                    txt = model.encode_text(tokens(tokenizer, batch["text"], device))
                    global_texts.append(txt.float().cpu().numpy())
        features.append(out.float().cpu().numpy())
        labels.append(batch["labels"].numpy())
        names.extend(batch["volume_name"])

    if not features or len(set(names)) != len(names):
        raise ValueError("Empty evaluation split or duplicate volume entries.")

    raw_global = np.concatenate(features)
    label_arr = np.concatenate(labels)
    if stage == 2:
        texts = build_prompt_texts(prompt=prompt, negative_prompt=negative_prompt, mode=prompt_mode)
        with autocast(device):
            text_emb = model.encode_text(tokens(tokenizer, texts, device)).float().cpu().numpy()
        scores = probabilities(raw_global, text_emb.reshape(len(PATHOLOGIES_18), 2, -1))
    else:
        scores = raw_global

    if not collect_retrieval or stage != 2:
        return np.asarray(names), label_arr, scores

    retrieval_data = {
        "global_image": raw_global,
        "global_text": np.concatenate(global_texts) if global_texts else None,
    }
    return np.asarray(names), label_arr, scores, retrieval_data


def compute_retrieval_summary(label_arr, retrieval_data):
    global_img = retrieval_data["global_image"]
    positive_mask = label_arr.sum(axis=1) > 0
    cand_global = global_img[positive_mask]
    cand_labels = label_arr[positive_mask]

    global_sim = l2_normalize(global_img) @ l2_normalize(cand_global).T
    i2i_all = image_to_image_map(global_sim, label_arr, cand_labels, ks=(1, 5, 10, 50))
    summary = {
        "image_to_image": {k: i2i_all[k] for k in ("map@5", "map@10", "map@50")},
    }
    if retrieval_data["global_text"] is not None:
        summary["report_to_image"] = report_to_image_recall(
            retrieval_data["global_text"], global_img, ks=(5, 10, 50, 100)
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=[1, 2], default=2)
    p.add_argument("--manifest", type=Path, default=Path("prepared/valid.json"))
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint path (defaults to assets/stage_2_hokact.pth for Stage 2, assets/stage_1_hokact.pth for Stage 1).",
    )
    p.add_argument("--text-model", default="assets/cxrbert", help="Local CXR-BERT directory")
    p.add_argument(
        "--trusted-checkpoint",
        action="store_true",
        help="Allow pickle deserialization for full training state bundles.",
    )
    add_eval_prompt(p)
    p.add_argument(
        "--retrieval",
        action="store_true",
        help="Also compute Stage 2 image-to-image MAP@K and report-to-image Recall@K.",
    )
    p.add_argument("--out", type=Path, default=Path("runs/eval-ctrate"))
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    if a.checkpoint is None:
        a.checkpoint = Path(f"assets/stage_{a.stage}_hokact.pth")
    if a.batch_size < 1 or a.workers < 0 or (a.stage == 2 and not a.text_model):
        p.error("Check batch size, workers, and text model path.")

    device = device_for(a.device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False

    bundle = load_bundle(a.checkpoint, a.trusted_checkpoint)
    state = state_from(bundle)
    tokenizer = None
    if a.stage == 1:
        model = HOKACTStage1Model(
            len(PATHOLOGIES_18), pretrained_backbone=False, use_global_query_decoder=True
        )
        meta = bundle["hierarchy_meta"]
        attach_hierarchy_heads(model, meta["loc_vocab"], meta["attr_vocab"], 512)
    else:
        model = HOKACTStage2Model(
            a.text_model,
            pretrained_backbone=False,
            use_global_query_decoder=True,
            load_text_weights=False,
        )
        tokenizer = AutoTokenizer.from_pretrained(a.text_model, trust_remote_code=True)
    strict_load(model, state)
    del state, bundle

    outputs = predict(
        model.to(device),
        a.stage,
        VolumeDataset(a.manifest),
        a.batch_size,
        a.workers,
        device,
        tokenizer,
        prompt=a.eval_prompt,
        negative_prompt=a.negative_prompt,
        prompt_mode=a.prompt_mode,
        collect_retrieval=bool(a.retrieval and a.stage == 2),
    )
    if a.retrieval and a.stage == 2:
        names, labels, scores, retrieval_data = outputs
    else:
        names, labels, scores = outputs
        retrieval_data = None

    result = metrics(labels, scores, include_threshold_metrics=True)
    if retrieval_data is not None:
        result["retrieval"] = compute_retrieval_summary(labels, retrieval_data)

    result.update(
        stage=a.stage,
        checkpoint=a.checkpoint.name,
        prompt_mode=a.prompt_mode if a.stage == 2 else None,
        positive_prompt=a.eval_prompt if (a.stage == 2 and a.prompt_mode == "template") else None,
        precision="bf16-forward" if device.type == "cuda" else "fp32",
    )
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / "predictions.npz",
        volume_names=names,
        labels=labels,
        scores=scores,
        classes=np.asarray(PATHOLOGIES_18),
    )
    save_json(a.out / "metrics.json", result)
    print(
        f"Volumes: {len(names)}, AUROC: {result['macro_auc']:.4f}, "
        f"ACC: {result['macro_acc']:.4f}, F1: {result['macro_f1']:.4f}, "
        f"Precision: {result['macro_precision']:.4f} ({result['evaluable_classes']}/18 classes)"
    )
    if "retrieval" in result:
        print(f"Retrieval: {result['retrieval']}")


if __name__ == "__main__":
    main()

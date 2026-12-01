"""Evaluation metrics for CT-RATE zero-shot abnormality diagnosis and retrieval."""

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

from .taxonomy import PATHOLOGIES_18


def _confusion_counts(y_true: np.ndarray, y_pred: np.ndarray):
    tp = float(np.logical_and(y_pred == 1, y_true == 1).sum())
    fp = float(np.logical_and(y_pred == 1, y_true == 0).sum())
    tn = float(np.logical_and(y_pred == 0, y_true == 0).sum())
    fn = float(np.logical_and(y_pred == 0, y_true == 1).sum())
    return tn, fp, fn, tp


def _find_roc_threshold(probabilities: np.ndarray, true_labels: np.ndarray) -> float:
    """Select threshold minimizing Euclidean distance to (FPR=0, TPR=1) on 100 grid points."""
    best_threshold = 0.0
    best_distance = float("inf")
    y_true = true_labels.astype(int)
    for threshold in np.linspace(0.0, 1.0, 100):
        predictions = (probabilities > threshold).astype(int)
        tn, fp, fn, tp = _confusion_counts(y_true, predictions)
        tpr = tp / max(tp + fn, 1.0)
        fpr = fp / max(fp + tn, 1.0)
        distance = ((1.0 - tpr) ** 2 + fpr**2) ** 0.5
        if distance <= best_distance:
            best_distance = distance
            best_threshold = float(threshold)
    return best_threshold


def _weighted_binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Support-weighted binary F1 across positive and negative classes."""
    tn, fp, fn, tp = _confusion_counts(y_true, y_pred)
    support_neg = tn + fp
    support_pos = tp + fn
    total = support_neg + support_pos
    if total <= 0:
        return 0.0

    prec_pos = tp / max(tp + fp, 1.0)
    rec_pos = tp / max(tp + fn, 1.0)
    f1_pos = 0.0 if (prec_pos + rec_pos) <= 0 else (2.0 * prec_pos * rec_pos) / (prec_pos + rec_pos)

    prec_neg = tn / max(tn + fn, 1.0)
    rec_neg = tn / max(tn + fp, 1.0)
    f1_neg = 0.0 if (prec_neg + rec_neg) <= 0 else (2.0 * prec_neg * rec_neg) / (prec_neg + rec_neg)
    return float((support_neg * f1_neg + support_pos * f1_pos) / total)


def diagnosis_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    class_names: Sequence[str] = PATHOLOGIES_18,
    include_threshold_metrics: bool = True,
) -> Dict[str, object]:
    """Compute macro AUROC, ACC, weighted F1, Precision, and per-class statistics."""
    if not np.isfinite(scores).all() or labels.shape != scores.shape:
        raise ValueError("Invalid prediction scores or label shape mismatch.")

    per_class_auc: Dict[str, Optional[float]] = {}
    per_class_detail: Dict[str, Dict[str, Optional[float]]] = {}
    aucs, accs, f1s, precs = [], [], [], []

    for idx, name in enumerate(class_names):
        y_true = labels[:, idx].astype(int)
        y_score = scores[:, idx].astype(np.float64)
        has_both = np.unique(y_true).size == 2
        auc = float(roc_auc_score(y_true, y_score)) if has_both else None
        per_class_auc[name] = auc
        if auc is not None:
            aucs.append(auc)

        if include_threshold_metrics:
            threshold = _find_roc_threshold(y_score, y_true) if has_both else 0.5
            y_pred = (y_score > threshold).astype(int)
            tn, fp, fn, tp = _confusion_counts(y_true, y_pred)
            acc = float((tp + tn) / max(tp + tn + fp + fn, 1.0))
            f1 = _weighted_binary_f1(y_true, y_pred)
            prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            accs.append(acc)
            f1s.append(f1)
            precs.append(prec)
            per_class_detail[name] = {
                "auc": auc,
                "acc": acc,
                "f1": f1,
                "precision": prec,
                "threshold": threshold,
            }

    result: Dict[str, object] = {
        "macro_auc": float(np.mean(aucs)) if aucs else None,
        "per_class_auc": per_class_auc,
        "evaluable_classes": len(aucs),
        "n": int(len(labels)),
    }
    if include_threshold_metrics:
        result.update(
            macro_acc=float(np.mean(accs)) if accs else None,
            macro_f1=float(np.mean(f1s)) if f1s else None,
            macro_precision=float(np.mean(precs)) if precs else None,
            per_class_detail=per_class_detail,
        )
    return result


def l2_normalize(values: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=axis, keepdims=True), eps)


def organ_pair_similarity(
    query_features: np.ndarray,
    candidate_features: np.ndarray,
    query_valid: np.ndarray,
    candidate_valid: np.ndarray,
    organ_weights: Sequence[float] = (1.3, 1.2, 0.7, 0.8),
) -> np.ndarray:
    """Compute mask-valid weighted cosine similarity across organ-conditioned representations."""
    query = l2_normalize(query_features)
    candidate = l2_normalize(candidate_features)
    scores = np.zeros((query.shape[0], candidate.shape[0]), dtype=np.float32)
    denominators = np.zeros_like(scores)
    for organ_idx, weight in enumerate(organ_weights):
        sim = query[:, organ_idx] @ candidate[:, organ_idx].T
        pair_valid = np.outer(
            query_valid[:, organ_idx], candidate_valid[:, organ_idx]
        ).astype(np.float32)
        scores += sim * pair_valid * float(weight)
        denominators += pair_valid * float(weight)
    out = scores / np.maximum(denominators, 1e-6)
    out[denominators <= 0] = 0.0
    return out


def _label_jaccard_matrix(query_labels: np.ndarray, candidate_labels: np.ndarray) -> np.ndarray:
    q = (query_labels > 0.5).astype(np.float32)
    c = (candidate_labels > 0.5).astype(np.float32)
    inter = q @ c.T
    union = q.sum(axis=1, keepdims=True) + c.sum(axis=1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-6), 0.0)


def image_to_image_map(
    similarity: np.ndarray,
    query_labels: np.ndarray,
    candidate_labels: np.ndarray,
    ks: Sequence[int] = (5, 10, 50),
) -> Dict[str, float]:
    """Compute CT-RATE protocol image-to-image MAP@K using multi-label Jaccard relevance."""
    if similarity.size == 0 or candidate_labels.shape[0] == 0:
        return {f"map@{k}": 0.0 for k in ks}
    relevance = _label_jaccard_matrix(query_labels, candidate_labels)
    rows = np.arange(similarity.shape[0])[:, None]
    cumulative = []
    out: Dict[str, float] = {}
    for k in ks:
        eff_k = min(int(k), similarity.shape[1])
        part = np.argpartition(-similarity, kth=eff_k - 1, axis=1)[:, :eff_k]
        ranked = part[rows, np.argsort(-similarity[rows, part], axis=1)]
        per_query = relevance[rows, ranked].mean(axis=1).tolist()
        cumulative.extend(per_query)
        out[f"map@{k}"] = float(np.mean(cumulative))
    return out


def report_to_image_recall(
    text_features: np.ndarray,
    image_features: np.ndarray,
    ks: Sequence[int] = (5, 10, 50, 100),
) -> Dict[str, float]:
    """Compute report-to-image Recall@K over paired validation studies."""
    if text_features.size == 0 or image_features.size == 0:
        return {f"recall@{k}": 0.0 for k in ks}
    sim = l2_normalize(text_features) @ l2_normalize(image_features).T
    gt = np.arange(sim.shape[0])[:, None]
    out: Dict[str, float] = {}
    for k in ks:
        eff_k = min(int(k), sim.shape[1])
        top = np.argpartition(-sim, kth=eff_k - 1, axis=1)[:, :eff_k]
        out[f"recall@{k}"] = float(np.any(top == gt, axis=1).mean())
    return out

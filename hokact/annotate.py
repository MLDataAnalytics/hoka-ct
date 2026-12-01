"""Extract four-field organ-hierarchical knowledge from CT-RATE reports via RadGraph-XL and Qwen3-8B."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prepare import load_table, save_json
from .taxonomy import (
    ORGAN_LOCATION_VOCAB,
    ORGAN_PATHOLOGIES,
    ORGANS,
    PATHOLOGIES_18,
    SEVERITY_VOCAB,
)
from .text import volume_name_to_accession_root

LOCATIONS = {organ: list(vocab) for organ, vocab in ORGAN_LOCATION_VOCAB.items()}
SEVERITIES = list(SEVERITY_VOCAB)


def source_text(value: Any) -> str:
    return "" if value != value else str(value).strip()


def load_radgraph_parser(model_type: str = "radgraph-xl", cuda_device: int = 0):
    """Initialize RadGraph-XL parser for clinical entity and relation extraction."""
    from radgraph import RadGraph, get_radgraph_processed_annotations

    cuda_index = cuda_device if cuda_device >= 0 and torch.cuda.is_available() else -1
    parser = RadGraph(batch_size=1, cuda=cuda_index, model_type=model_type)
    return parser, get_radgraph_processed_annotations


def parse_radgraph_mentions(parser_bundle, findings: str, impression: str) -> List[Dict[str, Any]]:
    """Run RadGraph-XL over report text to extract observations, anatomical modifiers, and certainty."""
    if parser_bundle is None:
        return []
    parser, process_fn = parser_bundle
    combined = " ".join(part for part in (findings, impression) if part).strip()
    if not combined:
        return []
    raw = parser([combined])
    processed = process_fn(raw)
    if isinstance(processed, dict):
        annotations = processed.get("processed_annotations", [])
        if annotations and isinstance(annotations[0], list):
            return annotations[0]
        return annotations
    if isinstance(processed, list) and processed:
        first = processed[0]
        if isinstance(first, dict):
            return first.get("processed_annotations", [])
        if isinstance(first, list):
            return first
    return []


def annotate_study(
    model,
    tokenizer,
    findings: str,
    impression: str,
    radgraph_mentions: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, str]]:
    """Normalize organ evidence snippets, anatomical location, and severity with Qwen3-8B."""
    instruction = (
        "You are a clinical radiology report structuring tool for four chest organs "
        "(lung, heart, esophagus, aorta). Given the free-text report sections and "
        "parsed RadGraph-XL mentions, return one JSON object keyed by the four organs. "
        "For each organ, return 'findings' and 'impression' as exact contiguous spans "
        "from their respective input sections (or an empty string if absent), 'loc' "
        "strictly from that organ's allowed location vocabulary or 'unknown', and "
        "'attr_severity' strictly from ['mild', 'moderate', 'severe', 'unknown']. "
        "Use 'unknown' whenever textual evidence is insufficient or negated. "
        "Allowed location vocabularies: "
        + json.dumps(LOCATIONS)
    )
    payload: Dict[str, Any] = {"findings": findings, "impression": impression}
    if radgraph_mentions is not None:
        payload["radgraph_mentions"] = radgraph_mentions

    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=1536)
    text = tokenizer.decode(output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True)
    text = text.split("</think>")[-1].strip().removeprefix("```json").removesuffix("```").strip()
    regions = json.loads(text)
    normalized: Dict[str, Dict[str, str]] = {}
    for organ in ORGANS:
        r = regions[organ]
        f_span = str(r.get("findings") or "")
        i_span = str(r.get("impression") or "")
        loc_val = str(r.get("loc") or "unknown")
        sev_val = str(r.get("attr_severity") or "unknown")
        if (
            f_span not in findings
            or i_span not in impression
            or loc_val not in LOCATIONS[organ] + ["unknown"]
            or sev_val not in SEVERITIES
        ):
            raise ValueError(f"Unverifiable quotation or out-of-vocabulary field for {organ}")
        normalized[organ] = {
            "findings": f_span,
            "impression": i_span,
            "loc": loc_val,
            "attr_severity": sev_val,
        }
    return normalized


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="CT-RATE data root directory")
    p.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Local Qwen3-8B model directory",
    )
    p.add_argument(
        "--radgraph-model",
        default="radgraph-xl",
        help="RadGraph model identifier (pass 'none' to skip RadGraph-XL)",
    )
    p.add_argument("--out", type=Path, required=True, help="Output directory for annotations")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    cache = a.out / "studies"
    cache.mkdir(exist_ok=True)
    algorithm = hashlib.blake2s().name

    labels = load_table(
        a.root / "multi_abnormality_labels/train_predicted_labels.csv", PATHOLOGIES_18
    )
    reports = load_table(
        a.root / "radiology_text_reports/train_reports.csv", ["Findings_EN", "Impressions_EN"]
    )

    parser_bundle = None
    if a.radgraph_model and a.radgraph_model.lower() != "none":
        parser_bundle = load_radgraph_parser(
            model_type=a.radgraph_model,
            cuda_device=0 if a.device == "cuda" else -1,
        )

    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            a.model,
            local_files_only=True,
            torch_dtype=torch.bfloat16 if a.device == "cuda" else torch.float32,
        )
        .eval()
        .to(a.device)
    )

    desc, conc, records, seen = {}, {}, {}, {}
    for name in sorted(set(labels.index) & set(reports.index)):
        study = volume_name_to_accession_root(name)
        report = reports.loc[name]
        f, i = source_text(report.Findings_EN), source_text(report.Impressions_EN)
        values = labels.loc[name, list(PATHOLOGIES_18)].tolist()
        if any(v not in (0, 1) for v in values):
            raise ValueError(f"Expected binary study labels for {study}")
        fingerprint = hashlib.new(
            algorithm, json.dumps([f, i, values], ensure_ascii=False).encode()
        ).hexdigest()
        if study in seen:
            if seen[study] != fingerprint:
                raise ValueError(f"Conflicting study records for {study}")
            continue
        seen[study] = fingerprint
        key = hashlib.new(algorithm, study.encode()).hexdigest()
        path = cache / f"{key}.json"
        if path.exists():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["source_hash"] != fingerprint:
                raise ValueError("Cached source hash mismatch; choose a fresh output directory.")
            regions = saved["regions"]
        else:
            mentions = parse_radgraph_mentions(parser_bundle, f, i) if parser_bundle else None
            regions = annotate_study(model, tokenizer, f, i, radgraph_mentions=mentions)
            save_json(
                path,
                {
                    "source_hash": fingerprint,
                    "model": str(a.model.resolve()),
                    "radgraph_model": a.radgraph_model,
                    "regions": regions,
                },
            )
        organs = {}
        for o in ORGANS:
            concept = {c: int(labels.at[name, c]) for c in ORGAN_PATHOLOGIES[o]}
            organs[o] = {
                "concept": concept,
                "abn": int(any(concept.values())),
                "loc": regions[o]["loc"],
                "attr_severity": regions[o]["attr_severity"],
            }
        desc[study] = {o: regions[o]["findings"] for o in ORGANS}
        conc[study] = {o: regions[o]["impression"] for o in ORGANS}
        records[study] = {"study_id": study, "split": "train", "organs": organs}

    save_json(a.out / "desc_info.json", desc)
    save_json(a.out / "conc_info.json", conc)
    tmp = a.out / "hierarchy.jsonl.tmp"
    with tmp.open("w", encoding="utf-8") as stream:
        for record in records.values():
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(a.out / "hierarchy.jsonl")


if __name__ == "__main__":
    main()

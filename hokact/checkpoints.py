"""Checkpoint serialization and strict model state loading."""

from pathlib import Path

import torch


def load_bundle(path, trusted=False):
    return torch.load(str(path), map_location="cpu", weights_only=not trusted, mmap=True)


def state_from(bundle):
    state = bundle.get("model", bundle.get("state_dict", bundle))
    if (
        not isinstance(state, dict)
        or not state
        or not all(torch.is_tensor(v) for v in state.values())
    ):
        raise ValueError("Invalid checkpoint state dictionary.")
    return state


def save_checkpoint(path, model, **metadata):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_bundle(path, dict(**metadata, model=state))


def export_checkpoint(out_dir, source_filename, stage, out_name):
    bundle = load_bundle(out_dir / source_filename)
    payload = dict(stage=stage, model=state_from(bundle))
    if stage == 1 and "hierarchy_meta" in bundle:
        payload["hierarchy_meta"] = bundle["hierarchy_meta"]
    save_bundle(out_dir / out_name, payload)


def strict_load(model, state):
    state = dict(state)
    model_keys = set(model.state_dict().keys())
    # Compatibility for deterministic BERT position_ids buffer across transformers versions.
    pos_key = "text_encoder.bert.embeddings.position_ids"
    if pos_key in state and pos_key not in model_keys:
        embeddings = model.text_encoder.bert.embeddings
        if not torch.equal(embeddings.position_ids.cpu(), state[pos_key]):
            raise ValueError("Checkpoint position IDs differ from the text encoder.")
        embeddings._non_persistent_buffers_set.discard("position_ids")
    # Compatibility for Stage 1 bundles with unused auxiliary classifier keys.
    for extra_key in ("voxel_classifier.weight", "voxel_classifier.bias"):
        if extra_key in state and extra_key not in model_keys:
            state.pop(extra_key)
    model.load_state_dict(state, strict=True)


def save_bundle(path, bundle):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(bundle, tmp)
    tmp.replace(path)

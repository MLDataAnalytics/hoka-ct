"""Study identifier parsing and radiology report text normalization."""

import re
from typing import Any


def volume_name_to_accession(volume_name: str) -> str:
    name = str(volume_name)
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def volume_name_to_accession_root(volume_name: str) -> str:
    accession = volume_name_to_accession(volume_name)
    return re.sub(r"_\d+$", "", accession)


def sanitize_text(text: Any) -> str:
    s = str(text or "")
    return s.replace('"', "").replace("'", "").replace("(", "").replace(")", "").strip()


def combine_report(findings: Any, impressions: Any) -> str:
    parts = [sanitize_text(findings), sanitize_text(impressions)]
    return " ".join([part for part in parts if part]).strip()

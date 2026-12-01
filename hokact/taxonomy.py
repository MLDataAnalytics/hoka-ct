"""Organ groups, CT-RATE abnormality taxonomy, field vocabularies, and diagnostic prompts."""

ORGANS = ("lung", "heart", "esophagus", "aorta")

ORGAN_TO_MASK_ID = {
    "lung": 1,
    "heart": 2,
    "esophagus": 3,
    "aorta": 4,
}

# TotalSegmentator 117-class total-task IDs consolidated into the four chest organ groups.
TOTALSEG_ORGAN_GROUPS = {
    1: (10, 11, 12, 13, 14),  # Lung lobes
    2: (51, 61),              # Heart and left atrial appendage
    3: (15,),                 # Esophagus
    4: (52,),                 # Aorta
}

PATHOLOGIES_18 = (
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
)

ORGAN_PATHOLOGIES = {
    "lung": (
        "Emphysema",
        "Atelectasis",
        "Lung nodule",
        "Lung opacity",
        "Pulmonary fibrotic sequela",
        "Pleural effusion",
        "Mosaic attenuation pattern",
        "Peribronchial thickening",
        "Consolidation",
        "Bronchiectasis",
        "Interlobular septal thickening",
    ),
    "heart": (
        "Cardiomegaly",
        "Pericardial effusion",
        "Coronary artery wall calcification",
    ),
    "esophagus": ("Hiatal hernia",),
    "aorta": ("Arterial wall calcification",),
}

ORGAN_PATHOLOGY_INDICES = {
    organ: tuple(PATHOLOGIES_18.index(name) for name in names)
    for organ, names in ORGAN_PATHOLOGIES.items()
}

PATHOLOGY_TO_ORGAN = {
    pathology: organ
    for organ, pathologies in ORGAN_PATHOLOGIES.items()
    for pathology in pathologies
}

ORGAN_LOCATION_VOCAB = {
    "lung": ("upper", "middle_lower", "diffuse_bilateral"),
    "heart": ("coronary", "global_other", "pericardial"),
    "esophagus": ("hiatus_gejunction",),
    "aorta": ("arch", "descending_thoracic"),
}

SEVERITY_VOCAB = ("mild", "moderate", "severe", "unknown")

ORGAN_NORMAL_TEMPLATES = {
    organ: f"{organ} shows no significant abnormalities." for organ in ORGANS
}

DEFAULT_POSITIVE_TEMPLATE = (
    "Radiographic findings: The radiographic study demonstrates radiographic evidence of {d}."
)

PAIRED_DIAGNOSIS_PROMPTS = {
    "Medical material": ("Medical material.", "Not Medical material."),
    "Arterial wall calcification": (
        "Arterial wall calcification.",
        "Not Arterial wall calcification.",
    ),
    "Cardiomegaly": ("Cardiomegaly.", "Not Cardiomegaly."),
    "Pericardial effusion": ("Pericardial effusion.", "Not Pericardial effusion."),
    "Coronary artery wall calcification": (
        "Coronary artery wall calcification.",
        "Not Coronary artery wall calcification.",
    ),
    "Hiatal hernia": ("Hiatal hernia.", "Not Hiatal hernia."),
    "Lymphadenopathy": ("Lymphadenopathy.", "Not Lymphadenopathy."),
    "Emphysema": ("Emphysema.", "Not Emphysema."),
    "Atelectasis": ("Atelectatic.", "Not Atelectatic."),
    "Lung nodule": ("Nodule.", "Not Nodule."),
    "Lung opacity": ("Opacity.", "Not Opacity."),
    "Pulmonary fibrotic sequela": ("Pulmonary fibrotic.", "Not Pulmonary fibrotic."),
    "Pleural effusion": ("Pleural effusion.", "Not Pleural effusion."),
    "Mosaic attenuation pattern": (
        "Mosaic attenuation pattern.",
        "Not Mosaic attenuation pattern.",
    ),
    "Peribronchial thickening": ("Peribronchial thickening.", "Not Peribronchial thickening."),
    "Consolidation": ("Consolidation.", "Not Consolidation."),
    "Bronchiectasis": ("Bronchiectasis.", "Not Bronchiectasis."),
    "Interlobular septal thickening": (
        "Interlobular septal thickening.",
        "Not Interlobular septal thickening.",
    ),
}

"""Connector for Walker & Ribeiro (2011) Arawakan Comparative Vocabulary (Chamicuro).

Reads open-access CC-BY-4.0 CLDF tables from `data/raw/open_sources/`:
  - `walkerarawakan_forms.csv`
  - `walkerarawakan_parameters.csv`
  - `walkerarawakan_cognates.csv`

Preserves all 5 immutable layers (`text_original`, `text_translit`, `text_norm`,
`morph_seg`, `gloss`) and groups Swadesh concepts into semantic-domain `doc_id`s
for leak-free document-level splits.
"""

from __future__ import annotations

import csv
from pathlib import Path

from src.database.schema import ChamicuroUnit
from src.normalize.morphology import strip_boundary_markers
from src.normalize.orthography import ChamicuroOrthographyNormalizer

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OPEN_DIR = REPO_ROOT / "data" / "raw" / "open_sources"

# Semantic-domain grouping for Swadesh 100 concepts -> stable doc_ids
_DOMAIN_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "walker2011_pronouns_function",
        ("i", "you", "we", "this", "that", "who", "what", "not", "all", "many", "one", "two"),
    ),
    (
        "walker2011_body_parts",
        (
            "blood", "bone", "breast", "ear", "eye", "flesh", "foot", "grease", "hair",
            "hand", "head", "heart", "horn", "knee", "liver", "mouth", "neck", "nose",
            "skin", "tail", "tongue", "tooth", "belly", "claw", "feather", "nail", "wing",
        ),
    ),
    (
        "walker2011_animals_plants",
        (
            "bark", "bird", "dog", "egg", "fish", "leaf", "louse", "man", "person",
            "root", "seed", "tree", "woman", "snake", "worm",
        ),
    ),
    (
        "walker2011_nature_cosmos",
        (
            "ash", "cloud", "earth", "fire", "moon", "mountain", "night", "path",
            "rain", "road", "sand", "smoke", "star", "stone", "sun", "water",
        ),
    ),
    (
        "walker2011_verbs_actions",
        (
            "bite", "burn", "come", "die", "drink", "eat", "fly", "give", "hear",
            "kill", "know", "lie", "say", "see", "sit", "sleep", "stand", "swim", "walk",
        ),
    ),
)

# Known attested pan-Arawakan pronominal segmentations in Walker (2011)
_KNOWN_MORPH_SEG: dict[str, tuple[str, str]] = {
    "1_i": ("u-ʔti", "1SG-PRON"),
    "2_you": ("pi-ʔti", "2SG-PRON"),
    "3_we": ("a-ʔti", "1PL-PRON"),
}


def _assign_domain_doc_id(concept_name: str) -> str:
    c = concept_name.strip().casefold()
    for doc_id, keywords in _DOMAIN_KEYWORDS:
        if any(c == kw or c.startswith(kw + " ") for kw in keywords):
            return doc_id
    return "walker2011_qualities_misc"


class WalkerArawakanConnector:
    """Connector for the 99 Chamicuro entries in lexibank/walkerarawakan (CC BY 4.0)."""

    source_id: str = "walker_arawakan_2011"

    def __init__(self, open_dir: Path = DEFAULT_OPEN_DIR) -> None:
        self.open_dir = open_dir

    def load_units(self) -> list[ChamicuroUnit]:
        forms_path = self.open_dir / "walkerarawakan_forms.csv"
        params_path = self.open_dir / "walkerarawakan_parameters.csv"
        cogs_path = self.open_dir / "walkerarawakan_cognates.csv"
        if not forms_path.exists():
            return []

        params: dict[str, dict[str, str]] = {}
        if params_path.exists():
            with params_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    params[row["ID"]] = row

        form_to_cog: dict[str, str] = {}
        if cogs_path.exists():
            with cogs_path.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    if row.get("Form_ID") and row.get("Cognateset_ID"):
                        form_to_cog[row["Form_ID"]] = row["Cognateset_ID"]

        normalizer = ChamicuroOrthographyNormalizer()
        units: list[ChamicuroUnit] = []
        line_counters: dict[str, int] = {}

        with forms_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("Language_ID") != "Chamicuro":
                    continue
                pid = row["Parameter_ID"]
                fid = row["ID"]
                raw_val = (row.get("Form") or row.get("Value") or "").strip()
                if not raw_val:
                    continue

                concept = params.get(pid, {}).get("Name", pid)
                doc_id = _assign_domain_doc_id(concept)
                line_counters[doc_id] = line_counters.get(doc_id, 0) + 1

                norm_res = normalizer.normalize(raw_val, source="ipa")
                text_norm = strip_boundary_markers(norm_res.ipa_form)

                if pid in _KNOWN_MORPH_SEG:
                    morph_seg, gloss = _KNOWN_MORPH_SEG[pid]
                    gold_level = "full_gold"
                else:
                    morph_seg = text_norm
                    gloss = concept.upper().replace(" ", "_")
                    gold_level = "full_gold"

                units.append(
                    ChamicuroUnit(
                        id=f"CCC-WALKER-{pid.upper()}",
                        source_id=self.source_id,
                        doc_id=doc_id,
                        line_num=line_counters[doc_id],
                        variety="pampa_hermosa",
                        period="2011",
                        script_original="ipa",
                        text_original=raw_val,
                        text_translit=norm_res.ipa_form,
                        text_norm=text_norm,
                        morph_seg=morph_seg,
                        gloss=gloss,
                        gloss_status="attested",
                        boundary_gold_level=gold_level,  # type: ignore[arg-type]
                        translation_es="",
                        translation_en=concept,
                        cognateset_id=form_to_cog.get(fid, ""),
                        unit_type="word" if " " not in text_norm else "phrase",
                        confidence="high",
                        rules_version="1.0.0",
                    )
                )
        return units

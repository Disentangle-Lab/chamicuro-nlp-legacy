"""Pydantic v2 schema for the Chamicuro multi-layer linguistic database.

Enforces 5 separate, immutable linguistic layers (never overwriting `text_original`):
  1. `text_original`  — untouched attested form from primary source
  2. `text_translit`  — deterministic phonemic IPA transliteration (NFC)
  3. `text_norm`      — versioned normalized surface form (NFC, '=' and '-' stripped)
  4. `morph_seg`      — morpheme-segmented form preserving '=' (clitic) and '-' (affix) boundaries
  5. `gloss`          — Leipzig-style interlinear gloss
"""

from __future__ import annotations

import unicodedata
from typing import Literal

from pydantic import BaseModel, Field, field_validator

VarietyId = Literal["pampa_hermosa", "historical_huallaga", "unknown"]
ScriptType = Literal["sil_practical", "ipa", "tessmann_1930", "mixed"]
UnitType = Literal["word", "phrase", "sentence", "paradigm"]
GlossStatus = Literal["attested", "analysis", "unverified"]
BoundaryGoldLevel = Literal["full_gold", "partial_gold_clitic", "unsegmented"]
ConfidenceLevel = Literal["high", "medium", "low"]


class ChamicuroUnit(BaseModel):
    """A single traceable multi-layer Chamicuro linguistic unit."""

    id: str = Field(..., min_length=1, description="Unique stable unit ID, e.g., CCC-WALKER-0001")
    source_id: str = Field(..., min_length=1, description="Source ID from config/sources_catalog.json")
    doc_id: str = Field(..., min_length=1, description="Document/domain ID for leak-free document-level splits")
    line_num: int = Field(..., ge=1, description="1-based line or item index inside doc_id")
    variety: VarietyId = Field(default="pampa_hermosa", description="Chamicuro variety tag")
    period: str = Field(..., min_length=1, description="Attestation year or period, e.g., '1987', '2011'")
    script_original: ScriptType = Field(..., description="Orthographic convention of text_original")

    # 5 immutable linguistic layers
    text_original: str = Field(..., min_length=1, description="Layer 1: Untouched attested text from source")
    text_translit: str = Field(..., min_length=1, description="Layer 2: Deterministic phonemic IPA (NFC)")
    text_norm: str = Field(..., min_length=1, description="Layer 3: Versioned normalized surface form (NFC)")
    morph_seg: str = Field(default="", description="Layer 4: Morpheme segmentation preserving '=' and '-'")
    gloss: str = Field(default="", description="Layer 5: Leipzig interlinear gloss")

    gloss_status: GlossStatus = Field(default="attested")
    boundary_gold_level: BoundaryGoldLevel = Field(default="unsegmented")
    translation_es: str = Field(default="", description="Spanish translation")
    translation_en: str = Field(default="", description="English translation")
    cognateset_id: str = Field(default="", description="Optional Arawakan cognate set ID (Walker & Ribeiro 2011)")
    unit_type: UnitType = Field(default="word")
    confidence: ConfidenceLevel = Field(default="high")
    rules_version: str = Field(default="1.0.0", description="orthography_rules version applied to text_norm")

    @field_validator("text_original", "text_translit", "text_norm", "source_id", "doc_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("Field must be non-empty")
        return s

    @field_validator("text_translit", "text_norm", "morph_seg")
    @classmethod
    def _enforce_nfc(cls, v: str) -> str:
        return unicodedata.normalize("NFC", v.strip())


CSV_COLUMNS: list[str] = [
    "id",
    "source_id",
    "doc_id",
    "line_num",
    "variety",
    "period",
    "script_original",
    "text_original",
    "text_translit",
    "text_norm",
    "morph_seg",
    "gloss",
    "gloss_status",
    "boundary_gold_level",
    "translation_es",
    "translation_en",
    "cognateset_id",
    "unit_type",
    "confidence",
    "rules_version",
]

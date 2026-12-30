"""Multi-source orthography normalizer for Chamicuro (ISO 639-3: ccc / Glottocode: cham1318).

Maps between:
  - SIL practical orthography (Parker 1987, 1994; e.g., `chamekolo`, `u'ti`, `ijnachale`)
  - Phonemic IPA (Parker 1991, 2010; Walker & Ribeiro 2011; e.g., `tʃamekolo`, `uʔti`, `ihnatʃale`)
  - Early 20th-century German/Spanish transcriptions (Tessmann 1930; e.g., `tsch`, `sch`)

Preserves the raw attested form alongside normalized IPA and practical SIL forms.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

OrthographySource = Literal["sil_practical", "ipa", "tessmann_1930"]

_APOSTROPHE_RE = re.compile(r"['ʼ’`´ʻ]")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class NormalizationResult:
    """Result of normalizing a Chamicuro surface form."""

    raw_form: str
    ipa_form: str
    practical_form: str
    source_convention: OrthographySource
    applied_rules: tuple[str, ...]


class ChamicuroOrthographyNormalizer:
    """Deterministic rule-based orthography normalizer for Chamicuro (`ccc`)."""

    # Ordered SIL practical -> IPA substitutions (longest digraphs first)
    _SIL_TO_IPA_RULES: tuple[tuple[str, str, str], ...] = (
        ("qu", "k", "sil_qu_to_k"),
        ("ch", "tʃ", "sil_ch_to_tʃ"),
        ("sh", "ʃ", "sil_sh_to_ʃ"),
        ("ll", "ʎ", "sil_ll_to_ʎ"),
        ("ts", "ts", "sil_ts_preserve"),
        ("hu", "w", "sil_hu_to_w"),
        ("ñ", "ɲ", "sil_ñ_to_ɲ"),
        ("j", "h", "sil_j_to_h"),
        ("c", "k", "sil_c_to_k"),
        ("y", "j", "sil_y_to_j"),
        ("r", "ɾ", "sil_r_to_ɾ"),
        ("aa", "aː", "sil_long_a"),
        ("ee", "eː", "sil_long_e"),
        ("ii", "iː", "sil_long_i"),
        ("oo", "oː", "sil_long_o"),
        ("uu", "uː", "sil_long_u"),
    )

    # Ordered Tessmann (1930) German/Spanish -> IPA substitutions
    _TESSMANN_TO_IPA_RULES: tuple[tuple[str, str, str], ...] = (
        ("tsch", "tʃ", "tess_tsch_to_tʃ"),
        ("sch", "ʃ", "tess_sch_to_ʃ"),
        ("ch", "h", "tess_ch_to_h"),
        ("qu", "k", "tess_qu_to_k"),
        ("ñ", "ɲ", "tess_ñ_to_ɲ"),
        ("j", "h", "tess_j_to_h"),
        ("c", "k", "tess_c_to_k"),
        ("y", "j", "tess_y_to_j"),
        ("r", "ɾ", "tess_r_to_ɾ"),
    )

    # Ordered IPA -> SIL practical substitutions (single-pass regex avoids chaining ch -> cj -> cy)
    _IPA_TO_SIL_MAP: dict[str, str] = {
        "tʃ": "ch",
        "tʂ": "ch",
        "ʃ": "sh",
        "ʂ": "sh",
        "ʎ": "ll",
        "ɲ": "ñ",
        "ʔ": "'",
        "h": "j",
        "j": "y",
        "ɾ": "r",
        "aː": "aa",
        "eː": "ee",
        "iː": "ii",
        "oː": "oo",
        "uː": "uu",
    }
    _IPA_TO_SIL_RE = re.compile(
        "|".join(re.escape(k) for k in sorted(_IPA_TO_SIL_MAP, key=len, reverse=True))
    )

    def normalize(
        self,
        text: str,
        *,
        source: OrthographySource = "sil_practical",
    ) -> NormalizationResult:
        """Normalize a Chamicuro string into canonical IPA and SIL practical orthography."""
        raw = unicodedata.normalize("NFC", text).strip()
        lowered = _WHITESPACE_RE.sub(" ", raw.casefold())
        applied: list[str] = []

        if source == "ipa":
            ipa = self._normalize_ipa(lowered, applied)
            practical = self.ipa_to_practical(ipa)
        elif source == "tessmann_1930":
            ipa = self._apply_rules(lowered, self._TESSMANN_TO_IPA_RULES, applied)
            ipa = self._normalize_glottal(ipa, applied)
            practical = self.ipa_to_practical(ipa)
        else:
            ipa = self._normalize_glottal(lowered, applied)
            ipa = self._apply_rules(ipa, self._SIL_TO_IPA_RULES, applied)
            practical = self.ipa_to_practical(ipa)

        return NormalizationResult(
            raw_form=raw,
            ipa_form=ipa,
            practical_form=practical,
            source_convention=source,
            applied_rules=tuple(applied),
        )

    def _normalize_glottal(self, text: str, applied: list[str]) -> str:
        updated = _APOSTROPHE_RE.sub("ʔ", text)
        if updated != text:
            applied.append("glottal_apostrophe_to_ʔ")
        return updated

    def _normalize_ipa(self, text: str, applied: list[str]) -> str:
        out = self._normalize_glottal(text, applied)
        replacements = (
            ("š", "ʃ", "ipa_s_caron_to_ʃ"),
            ("č", "tʃ", "ipa_c_caron_to_tʃ"),
            ("y", "j", "ipa_y_to_j"),
            ("r", "ɾ", "ipa_r_to_ɾ"),
            ("'", "ʔ", "ipa_apostrophe_to_ʔ"),
            (":", "ː", "ipa_colon_to_length"),
        )
        for src, dst, rule_name in replacements:
            if src in out:
                out = out.replace(src, dst)
                applied.append(rule_name)
        return out

    @staticmethod
    def _apply_rules(
        text: str,
        rules: tuple[tuple[str, str, str], ...],
        applied: list[str],
    ) -> str:
        out = text
        for src, dst, rule_name in rules:
            if src in out:
                if src == dst:
                    continue
                out = out.replace(src, dst)
                applied.append(rule_name)
        return out

    def ipa_to_practical(self, ipa_text: str) -> str:
        """Convert normalized IPA into SIL Peru practical Chamicuro orthography."""
        out = unicodedata.normalize("NFC", ipa_text).strip().casefold()
        return self._IPA_TO_SIL_RE.sub(lambda m: self._IPA_TO_SIL_MAP[m.group(0)], out)


def normalize_chamicuro(
    text: str,
    *,
    source: OrthographySource = "sil_practical",
) -> NormalizationResult:
    """Convenience wrapper around ChamicuroOrthographyNormalizer."""
    return ChamicuroOrthographyNormalizer().normalize(text, source=source)

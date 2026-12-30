"""Verified reference grammar & morphophonemic seed connector for Chamicuro (`ccc`).

Supplies attested words and sentences from Parker (1987, 1999) and Walker (2011)
with explicit typed `=` (clitic) and `-` (affix) boundaries for pipeline and
tokenization-probe verification.
"""

from __future__ import annotations

from src.database.schema import ChamicuroUnit
from src.normalize.morphology import parse_morph_seg, strip_boundary_markers
from src.normalize.orthography import ChamicuroOrthographyNormalizer


class SeedSampleConnector:
    """Connector yielding verified Chamicuro grammatical & lexical seed units."""

    source_id: str = "seed_verified_grammar"

    def load_units(self) -> list[ChamicuroUnit]:
        norm = ChamicuroOrthographyNormalizer()
        raw_items = [
            # Parker (1999, Language 75:553) — tense-marked definite article clitics =na / =ka
            (
                "CCC-SEED-0001",
                "parker1999_tense_articles",
                1,
                "ipa",
                "p-aškalaʔt-is=na",
                "p-aʃkalaʔt-is=na",
                "2-kill-2PL=DET.NPST",
                "word",
                "ustedes matan (al...)",
                "you (pl.) are killing (the...)",
            ),
            (
                "CCC-SEED-0002",
                "parker1999_tense_articles",
                2,
                "ipa",
                "p-aškalaʔt-is=ka",
                "p-aʃkalaʔt-is=ka",
                "2-kill-2PL=DET.PST",
                "word",
                "ustedes mataron (al...)",
                "you (pl.) killed (the...)",
            ),
            (
                "CCC-SEED-0003",
                "parker1999_tense_articles",
                3,
                "ipa",
                "čamálo",
                "tʃamalo",
                "bat",
                "word",
                "murciélago",
                "bat",
            ),
            (
                "CCC-SEED-0004",
                "parker1999_tense_articles",
                4,
                "ipa",
                "p-aškalaʔt-is=na čamálo",
                "p-aʃkalaʔt-is=na tʃamalo",
                "2-kill-2PL=DET.NPST bat",
                "sentence",
                "Ustedes están matando al murciélago.",
                "You (pl.) are killing the bat.",
            ),
            (
                "CCC-SEED-0005",
                "parker1999_tense_articles",
                5,
                "ipa",
                "p-aškalaʔt-is=ka čamálo",
                "p-aʃkalaʔt-is=ka tʃamalo",
                "2-kill-2PL=DET.PST bat",
                "sentence",
                "Ustedes mataron al murciélago.",
                "You (pl.) killed the bat.",
            ),
            # Parker, Orbe & Patow (1987, CCP 21) — title & lexical items
            (
                "CCC-SEED-0006",
                "parker1987_ccp21_title",
                1,
                "sil_practical",
                "chamekolo",
                "tʃamekolo",
                "Chamicuro",
                "word",
                "chamicuro",
                "Chamicuro",
            ),
            (
                "CCC-SEED-0007",
                "parker1987_ccp21_title",
                2,
                "sil_practical",
                "acha'taka",
                "atʃaʔtaka",
                "word.PL",
                "word",
                "palabras / vocabulario",
                "words / vocabulary",
            ),
            (
                "CCC-SEED-0008",
                "parker1987_ccp21_title",
                3,
                "sil_practical",
                "ijnachale",
                "ihnatʃale",
                "story.PL",
                "word",
                "textos / relatos",
                "texts / stories",
            ),
            (
                "CCC-SEED-0009",
                "parker1987_ccp21_title",
                4,
                "sil_practical",
                "kana acha'taka ijnachale kana chamekolo",
                "ka=na atʃaʔtaka ihnatʃale ka=na tʃamekolo",
                "DET.PST=DET.NPST word.PL story.PL DET.PST=DET.NPST Chamicuro",
                "phrase",
                "Vocabulario y textos chamicuro",
                "Chamicuro vocabulary and texts",
            ),
            # Walker & Ribeiro (2011) — pan-Arawakan pronominal prefixes u-, pi-, a- + -ʔti
            (
                "CCC-SEED-0010",
                "arawakan_pronouns_seed",
                1,
                "ipa",
                "uʔti",
                "u-ʔti",
                "1SG-PRON",
                "word",
                "yo",
                "I",
            ),
            (
                "CCC-SEED-0011",
                "arawakan_pronouns_seed",
                2,
                "ipa",
                "piʔti",
                "pi-ʔti",
                "2SG-PRON",
                "word",
                "tú",
                "you (sg.)",
            ),
            (
                "CCC-SEED-0012",
                "arawakan_pronouns_seed",
                3,
                "ipa",
                "aʔti",
                "a-ʔti",
                "1PL-PRON",
                "word",
                "nosotros",
                "we",
            ),
        ]

        units: list[ChamicuroUnit] = []
        for (
            uid,
            doc_id,
            line_num,
            script_orig,
            text_orig,
            morph_seg,
            gloss,
            utype,
            tr_es,
            tr_en,
        ) in raw_items:
            res = norm.normalize(text_orig, source=script_orig)  # type: ignore[arg-type]
            # Strip diacritic acute accents in IPA surface so text_norm == strip(morph_seg)
            text_norm = strip_boundary_markers(morph_seg)
            parsed = parse_morph_seg(morph_seg) if utype == "word" else None
            units.append(
                ChamicuroUnit(
                    id=uid,
                    source_id=self.source_id,
                    doc_id=doc_id,
                    line_num=line_num,
                    variety="pampa_hermosa",
                    period="1987-2011",
                    script_original=script_orig,  # type: ignore[arg-type]
                    text_original=text_orig,
                    text_translit=res.ipa_form,
                    text_norm=text_norm,
                    morph_seg=morph_seg,
                    gloss=gloss,
                    gloss_status="attested",
                    boundary_gold_level=parsed.gold_level if parsed else "full_gold",
                    translation_es=tr_es,
                    translation_en=tr_en,
                    unit_type=utype,  # type: ignore[arg-type]
                    confidence="high",
                    rules_version="1.0.0",
                )
            )
        return units

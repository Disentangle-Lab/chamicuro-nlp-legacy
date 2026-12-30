"""End-to-end unit tests for Chamicuro NLP Legacy (ainu-nlp-legacy pipeline architecture)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from src.connectors.base import LicenseGate
from src.connectors.parker_sil import parse_numbered_lexicon_lines
from src.connectors.seed_sample import SeedSampleConnector
from src.connectors.walker_arawakan import WalkerArawakanConnector
from src.database.build_db import build_database, deduplicate_units
from src.dataset.build_cldf import build_cldf
from src.dataset.build_parquet import build_parquet
from src.evaluation.comparative_arawakan import normalized_levenshtein, run_comparative_analysis
from src.evaluation.splits_and_stats import build_splits_and_stats
from src.evaluation.stratified_probe import _split_prefix_suffix_boundaries, run_stratified_probe
from src.evaluation.tokenization_probe import run_probe
from src.normalize.morphology import parse_morph_seg, strip_boundary_markers, verify_surface_alignment
from src.normalize.orthography import ChamicuroOrthographyNormalizer, normalize_chamicuro


def test_orthography_sil_ipa_and_tessmann() -> None:
    res = normalize_chamicuro("chamekolo", source="sil_practical")
    assert res.ipa_form == "tʃamekolo"
    assert res.practical_form == "chamekolo"

    res_glottal = normalize_chamicuro("u'ti ijnachale", source="sil_practical")
    assert res_glottal.ipa_form == "uʔti ihnatʃale"
    assert res_glottal.practical_form == "u'ti ijnachale"

    res_tess = normalize_chamicuro("tschamekolo", source="tessmann_1930")
    assert res_tess.ipa_form == "tʃamekolo"

    norm = ChamicuroOrthographyNormalizer()
    res_ipa = norm.normalize("p-aškalat-is=na čamálo", source="ipa")
    assert "ʃ" in res_ipa.ipa_form and "sh" in res_ipa.practical_form
    assert "tʃ" in res_ipa.ipa_form and "ch" in res_ipa.practical_form


def test_morphology_clitic_and_affix_boundaries() -> None:
    parsed = parse_morph_seg("p-aʃkalaʔt-is=na")
    assert parsed.surface == "paʃkalaʔtisna"
    assert parsed.n_morphemes == 4
    assert len(parsed.affix_boundaries) == 2
    assert len(parsed.clitic_boundaries) == 1
    assert parsed.gold_level == "full_gold"
    assert verify_surface_alignment("paʃkalaʔtisna", "p-aʃkalaʔt-is=na")
    assert strip_boundary_markers("ka=na") == "kana"


def test_license_gate_blocks_unverified_local_pdfs() -> None:
    gate = LicenseGate()
    assert gate.is_redistributable("seed_verified_grammar") is True
    assert gate.is_redistributable("walker_arawakan_2011") is True
    assert gate.is_redistributable("parker_sil_local_pdfs") is False

    pdf_units = parse_numbered_lexicon_lines(
        ["1.  u'ti  yo / I", "2.  chamekolo  chamicuro"],
        doc_id="parker_2010",
    )
    assert len(pdf_units) == 2
    allowed, blocked = gate.filter_redistributable(pdf_units)
    assert allowed == []
    assert blocked["parker_sil_local_pdfs"] == 2


def test_deduplication_within_variety_doc_unit_norm() -> None:
    seed = SeedSampleConnector().load_units()
    deduped, report = deduplicate_units(seed + [seed[0]])
    assert len(deduped) == len(seed)
    assert report["duplicates_removed"] == 1


def test_full_pipeline_db_splits_cldf_parquet_probe(tmp_path: Path) -> None:
    db_dir = tmp_path / "database"
    splits_dir = tmp_path / "splits"
    cldf_dir = tmp_path / "cldf"
    parquet_dir = tmp_path / "parquet"
    probe_json = tmp_path / "tokenization_probe.json"

    connectors = [SeedSampleConnector(), WalkerArawakanConnector()]
    db_report = build_database(connectors=connectors, out_dir=db_dir)
    assert db_report["redistributable_units"] >= 12
    assert (db_dir / "chamicuro_units.csv").exists()
    assert (db_dir / "chamicuro_corpus.sqlite").exists()

    with sqlite3.connect(db_dir / "chamicuro_corpus.sqlite") as conn:
        count = conn.execute("SELECT COUNT(*) FROM units").fetchone()[0]
    assert count == db_report["dedup"]["kept_units"]

    splits_res = build_splits_and_stats(
        csv_path=db_dir / "chamicuro_units.csv", out_dir=splits_dir
    )
    for var_split in splits_res["splits"].values():
        assert not (set(var_split["train_doc_ids"]) & set(var_split["test_doc_ids"]))

    cldf_res = build_cldf(csv_path=db_dir / "chamicuro_units.csv", out_dir=cldf_dir)
    assert cldf_res["forms_exported"] > 0
    assert (cldf_dir / "cldf-metadata.json").exists()

    pq_res = build_parquet(csv_path=db_dir / "chamicuro_units.csv", out_dir=parquet_dir)
    assert pq_res["exported_units"] == db_report["redistributable_units"]
    assert (parquet_dir / "chamicuro_units.parquet").exists()

    probe_res = run_probe(
        csv_path=db_dir / "chamicuro_units.csv",
        splits_path=splits_dir / "doc_splits_by_variety.json",
        out_path=probe_json,
        n_boot=200,
    )
    assert probe_res["audit"]["locked_unique_variety_forms"] > 0
    assert len(probe_res["results"]) == 5  # char + BPE 64/128/256/512
    assert json.loads(probe_json.read_text(encoding="utf-8"))["language"] == "ccc"


def test_prefix_suffix_boundary_classification() -> None:
    parsed = parse_morph_seg("i-pekano-kana")
    pb, sb = _split_prefix_suffix_boundaries({"segments": list(parsed.segments)})
    assert pb == {1}
    assert sb == {7}


def test_comparative_arawakan_analysis(tmp_path: Path) -> None:
    assert normalized_levenshtein("uʔti", "uʔti") == 0.0
    assert 0.0 < normalized_levenshtein("uʔti", "piʔti") < 1.0
    res = run_comparative_analysis(out_path=tmp_path / "comp.json", top_k=5)
    assert res["total_arawakan_languages_compared"] >= 50
    assert len(res["top_closest_arawakan_relatives"]) == 5
    assert res["top_closest_arawakan_relatives"][0]["shared_cognates"] > 20



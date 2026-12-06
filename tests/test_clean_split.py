import sys, pathlib
import pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import clean_split as cs


def test_operator_match_ignores_punctuation_and_suffix():
    assert cs.is_operator("Waymo LLC", "Waymo, LLC")


def test_entity_key_normalises_case():
    assert cs.entity_key("Waymo LLC") == cs.entity_key("WAYMO llc")

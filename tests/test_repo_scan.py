"""The organisers' repo scan must only treat serve.py and the monsoonverse package as inference code,
and must never raise a date / weather-source / archive flag."""
from pathlib import Path

from monsoon_r1.repo_scan import scan

REPO = Path(__file__).resolve().parents[1]


def test_inference_files_are_server_only():
    r = scan(REPO)
    files = r["inference_files"]
    assert "serve.py" in files
    assert all(f == "serve.py" or f.replace("\\", "/").startswith("monsoonverse/") for f in files), files


def test_no_cheat_flags():
    r = scan(REPO)
    bad = [f for f in r["flags"] if "checkpoint" not in f["what"]]   # checkpoint arrives with trained weights
    assert not bad, bad
    assert r["health"]["server_separate_from_ui"]

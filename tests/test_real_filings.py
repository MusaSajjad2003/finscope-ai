import json

import pandas as pd
import pytest

from finscope import config

PARQUET = config.DATA_PROCESSED / "chunks.parquet"
pytestmark = pytest.mark.skipif(not PARQUET.exists(),
                                reason="run scripts/build_chunks.py first")

CORE = {"business", "risk_factors", "mdna"}
MIN_SECTION_CHARS = {"business": 5000, "risk_factors": 15000, "mdna": 8000}


@pytest.fixture(scope="module")
def df():
    return pd.read_parquet(PARQUET)


def test_all_filings_present(df):
    manifest = json.loads((config.DATA_PROCESSED / "manifest.json").read_text(encoding="utf-8"))
    assert df.groupby(["ticker", "fiscal_year"]).ngroups == len(manifest)


def test_core_sections_found_for_every_filing(df):
    for (ticker, fy), g in df.groupby(["ticker", "fiscal_year"]):
        missing = CORE - set(g["section"])
        assert not missing, f"{ticker} FY{fy} is missing {missing}"


def test_section_sizes_are_plausible(df):
    sizes = df.groupby(["ticker", "fiscal_year", "section"])["n_chars"].sum()
    for (ticker, fy, section), n in sizes.items():
        if section in MIN_SECTION_CHARS:
            assert n >= MIN_SECTION_CHARS[section], f"{ticker} FY{fy} {section}: only {n} chars"


def test_chunk_lengths_within_limit(df):
    assert df["n_chars"].max() <= 1700


def test_chunk_ids_unique(df):
    assert df["chunk_id"].is_unique


def test_sections_contain_expected_vocabulary(df):
    for (ticker, fy), g in df.groupby(["ticker", "fiscal_year"]):
        mdna = " ".join(g[g["section"] == "mdna"]["text"]).lower()
        risk = " ".join(g[g["section"] == "risk_factors"]["text"]).lower()
        assert "revenue" in mdna or "net sales" in mdna, f"{ticker} FY{fy} MD&A looks wrong"
        assert "risk" in risk, f"{ticker} FY{fy} risk factors look wrong"
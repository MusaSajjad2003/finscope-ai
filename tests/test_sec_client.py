from finscope import sec_client


def fake_submissions():
    return {"filings": {"recent": {
        "form": ["8-K", "10-K", "10-K/A", "10-K", "10-Q", "10-K"],
        "accessionNumber": ["a1", "a2", "a3", "a4", "a5", "a6"],
        "filingDate": ["2025-01-01", "2024-11-01", "2024-12-01", "2023-11-01", "2024-05-01", "2022-11-01"],
        "reportDate": ["", "2024-09-28", "2024-09-28", "2023-09-30", "2024-03-30", "2022-09-24"],
        "primaryDocument": ["x", "d2.htm", "d3.htm", "d4.htm", "d5.htm", "d6.htm"],
    }}}


def test_select_10k_excludes_amendments_and_other_forms():
    out = sec_client.select_10k_filings(fake_submissions(), 5)
    assert [f["accession"] for f in out] == ["a2", "a4", "a6"]


def test_select_10k_respects_n_and_sorts_desc():
    out = sec_client.select_10k_filings(fake_submissions(), 2)
    assert len(out) == 2 and out[0]["report_date"] > out[1]["report_date"]


def test_filing_url_format():
    url = sec_client.filing_url("0000320193", "0000320193-24-000123", "aapl-20240928.htm")
    assert url == "https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm"
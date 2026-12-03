"""Thin, polite client for SEC EDGAR (10 req/s limit; User-Agent required)."""
import json
import time
from pathlib import Path

import requests

from . import config

_SESSION = requests.Session()
_MIN_INTERVAL = 0.2  # seconds between requests
_last_call = 0.0


def _get(url: str, retries: int = 3) -> requests.Response:
    global _last_call
    if not config.SEC_USER_AGENT:
        raise RuntimeError("Set SEC_USER_AGENT in .env (name + email) before calling SEC.")
    headers = {"User-Agent": config.SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}
    for attempt in range(retries):
        wait = _MIN_INTERVAL - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        resp = _SESSION.get(url, headers=headers, timeout=60)
        if resp.status_code == 200:
            return resp
        if resp.status_code in (429, 503):
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


def get_submissions(cik: str) -> dict:
    return _get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()


def get_company_facts(cik: str) -> dict:
    return _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").json()


def select_10k_filings(submissions: dict, n: int) -> list[dict]:
    """Return the n most recent 10-K filings (excludes 10-K/A amendments)."""
    recent = submissions["filings"]["recent"]
    rows = []
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            rows.append({
                "accession": recent["accessionNumber"][i],
                "filing_date": recent["filingDate"][i],
                "report_date": recent["reportDate"][i],
                "primary_document": recent["primaryDocument"][i],
            })
    rows.sort(key=lambda r: r["report_date"], reverse=True)
    return rows[:n]


def filing_url(cik: str, accession: str, primary_document: str) -> str:
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
        f"{accession.replace('-', '')}/{primary_document}"
    )


def download_filing(cik: str, filing: dict, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{filing['report_date']}_10-K.html"
    if path.exists() and path.stat().st_size > 100_000:
        return path  # cached
    url = filing_url(cik, filing["accession"], filing["primary_document"])
    path.write_bytes(_get(url).content)
    return path


def save_json(obj: dict, path: Path) -> None:
    path.write_text(json.dumps(obj), encoding="utf-8")
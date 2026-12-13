import pytest

from finscope import config

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = config.ROOT / "app"
PAGES = ["Home.py", "pages/1_Ask_the_Filings.py", "pages/2_Financials_and_Tone.py",
         "pages/3_Peers_and_Alerts.py", "pages/4_Research_Brief.py"]
needs_data = pytest.mark.skipif(not (config.DATA_PROCESSED / "sentiment_chunks.parquet").exists(),
                                reason="run the pipeline first")


@needs_data
@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(page):
    at = AppTest.from_file(str(APP / page), default_timeout=120).run()
    assert not at.exception, [str(e.value) for e in at.exception]

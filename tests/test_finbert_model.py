import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from finscope import sentiment  # noqa: E402

TEXTS = [
    "Revenue grew 25% year over year, driven by record demand and strong margin expansion.",
    "We reported a significant net loss, and our liquidity may be insufficient to meet our obligations.",
    "The company's fiscal year ends on the last Sunday of September.",
]


@pytest.fixture(scope="module")
def probs():
    return sentiment.score_texts(TEXTS, batch_size=2)


def test_probabilities_are_valid(probs):
    assert probs.shape == (3, 3)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)


def test_clear_examples_get_expected_labels(probs):
    labels = [sentiment.LABELS[i] for i in probs.argmax(axis=1)]
    assert labels[0] == "positive"
    assert labels[1] == "negative"
    net = probs[:, 0] - probs[:, 1]
    assert net[0] > net[2] > net[1]
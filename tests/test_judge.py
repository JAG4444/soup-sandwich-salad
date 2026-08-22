"""Unit tests for judge.py on a hand-built 6d stub vocabulary. No model needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import judge as J
from judge import Judge, softmax, normalize_input


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


class StubStore:
    model_name = "stub-6d"
    dim = 6

    def __init__(self, words):
        self.vocab = {w: i for i, w in enumerate(words)}
        self.matrix = np.stack([unit(v) for v in words.values()])


# Axes: 0=soup, 1=salad, 2=sandwich, 3-5=non-food noise.
# Lexicon words form two cyclic trios (each a rotation of the same pattern),
# so per-anchor calibration biases are exactly equal and "chimera" lands balanced.
WORDS = {
    "soup": [1, 0, 0, 0.1, 0, 0],
    "salad": [0, 1, 0, 0.1, 0, 0],
    "sandwich": [0, 0, 1, 0.1, 0, 0],
    "broth": [0.9, 0.1, 0.05, 0.1, 0, 0],
    "coleslaw": [0.05, 0.9, 0.1, 0.1, 0, 0],
    "burger": [0.1, 0.05, 0.9, 0.1, 0, 0],
    "stew": [0.8, 0.15, 0.1, 0.1, 0, 0],
    "greens": [0.1, 0.8, 0.15, 0.1, 0, 0],
    "panini": [0.15, 0.1, 0.8, 0.1, 0, 0],
    "chimera": [0.5, 0.5, 0.5, 0.1, 0, 0],
    "quantum": [-0.1, -0.1, -0.1, 0, 1, 0.5],
    "fry": [0.2, 0.3, 0.5, 0.1, 0, 0],
    "grandma": [0.3, 0.3, 0.3, 0.5, 0.2, 0],
    "jalapeno": [0.3, 0.5, 0.3, 0.1, 0, 0],
    "molasses": [0.4, 0.2, 0.2, 0.1, 0, 0],
    "hot": [0.4, 0.2, 0.3, 0.3, 0, 0],
    "dog": [0.1, 0.1, 0.4, 0.5, 0.1, 0],
    "the": [0.1, 0.1, 0.1, 0.9, 0.3, 0],
}

LEXICON = ["broth", "coleslaw", "burger", "stew", "greens", "panini"]


@pytest.fixture(scope="module")
def court():
    return Judge(StubStore(WORDS), lexicon=LEXICON)


def test_softmax_sums_to_one():
    s = softmax(np.array([0.3, 0.1, 0.5]) / 0.05)
    assert abs(s.sum() - 1.0) < 1e-12
    assert s.argmax() == 2


def test_softmax_shift_invariant():
    a = softmax(np.array([1.0, 2.0, 3.0]))
    b = softmax(np.array([11.0, 12.0, 13.0]))
    assert np.allclose(a, b)


def test_normalize_input():
    assert normalize_input("  Grilled   CHEESE\n") == "grilled cheese"


def test_scores_sum_to_one(court):
    r = court.judge("broth")
    total = sum(s["share"] for s in r["scores"])
    assert abs(total - 1.0) < 1e-4
    assert [s["category"] for s in r["scores"]] == ["soup", "salad", "sandwich"]


def test_obvious_winners(court):
    assert court.judge("broth")["verdict"]["winner"] == "soup"
    assert court.judge("coleslaw")["verdict"]["winner"] == "salad"
    assert court.judge("panini")["verdict"]["winner"] == "sandwich"


def test_anchor_self_judgment_decisive(court):
    r = court.judge("soup")
    assert r["verdict"]["winner"] == "soup"
    assert r["verdict"]["tier"] == "decisive"


def test_depluralize_ies(court):
    r = court.judge("fries")
    token = r["tokens"][0]
    assert token["used"] and token["via"] == "depluralized"
    assert r["normalized"] == "fries"


def test_molasses_not_mangled(court):
    token = court.judge("molasses")["tokens"][0]
    assert token["via"] == "exact"


def test_unicode_fold(court):
    token = court.judge("jalapeño")["tokens"][0]
    assert token["used"] and token["via"] == "unfolded"


def test_possessive_resolves(court):
    token = court.judge("grandma's")["tokens"][0]
    assert token["used"]
    assert token["via"] in ("punctuation", "depluralized")


def test_stopwords_dropped_unless_alone(court):
    r = court.judge("cup of broth")
    vias = {t["token"]: t["via"] for t in r["tokens"]}
    assert vias["of"] == "dropped_stopword"
    r2 = court.judge("the")
    assert r2["tokens"][0]["used"]


def test_multiword_averages(court):
    r = court.judge("hot dog")
    assert all(t["used"] for t in r["tokens"])
    assert "error" not in r


def test_all_oov_returns_error(court):
    r = court.judge("zzxqvw")
    assert r["error"]["code"] == "out_of_vocabulary"


def test_empty_and_too_long_raise(court):
    with pytest.raises(ValueError, match="empty_input"):
        court.judge("   ")
    with pytest.raises(ValueError, match="too_long"):
        court.judge("x" * 300)
    with pytest.raises(ValueError, match="too_long"):
        court.judge("broth " * 20)


def test_jurisdiction_tier(court):
    r = court.judge("quantum")
    assert r["verdict"]["tier"] == "jurisdiction"
    assert not r["verdict"]["is_food"]
    assert "OUTSIDE THE DOMAIN" in r["verdict"]["headline"]


def test_balanced_tier(court):
    r = court.judge("chimera")
    assert r["verdict"]["tier"] == "balanced"
    assert "LINEAR COMBINATION" in r["verdict"]["headline"]


def test_quip_and_theorem_deterministic(court):
    r1 = court.judge("broth")["verdict"]
    r2 = court.judge("broth")["verdict"]
    assert r1["quip"] == r2["quip"]
    assert r1["theorem"] == r2["theorem"]
    assert r1["theorem"].count(".") == 2


def test_partial_evidence_caps_tier(court):
    r = court.judge("zzxqvw broth qqqqq")
    v = r["verdict"]
    assert v["partial_evidence"]
    assert v["tier"] not in ("decisive",)
    assert v["note"] == J.PARTIAL_NOTE


def test_precedents_exclude_self(court):
    r = court.judge("broth")
    foods = [p["food"] for p in r["precedents"]]
    assert "broth" not in foods
    assert len(foods) == 3
    assert all(set(p) == {"food", "similarity", "winner", "share"} for p in r["precedents"])


def test_calibration_bias_shape(court):
    assert court.anchor_bias.shape == (3,)
    assert np.all(np.abs(court.anchor_bias) < 1.0)


def test_json_native_types(court):
    r = court.judge("burger")
    for s in r["scores"]:
        assert isinstance(s["cosine"], float) and isinstance(s["share"], float)
    assert isinstance(r["verdict"]["margin_cosine"], float)

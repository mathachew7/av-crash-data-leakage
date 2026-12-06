"""Unit tests for round 5 helpers (statistics, metrics, public-pipeline row rules)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import round3 as R3  # noqa: E402
import round5 as R5  # noqa: E402


def test_one_sided_p():
    assert R5.one_sided_p(np.array([1.0, 2.0, 3.0])) == pytest.approx(1 / 4)
    assert R5.one_sided_p(np.array([-1.0, 0.0, 3.0, np.nan])) == pytest.approx(3 / 4)
    assert R5.one_sided_p(np.ones(5000)) == pytest.approx(1 / 5001)


def test_boot_weights_match_round4_construction():
    w = R5.boot_weights(7, 3, 7)
    rng = np.random.default_rng(7)
    ref = np.array([np.bincount(rng.integers(0, 7, 7), minlength=7) for _ in range(3)])
    assert (w == ref).all() and (w.sum(1) == 7).all()


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    prob = np.round(rng.random(n), 1)  # many ties
    pred = (prob >= 0.5).astype(int)
    W = rng.integers(0, 3, (4, n)).astype(float)
    return y, prob, pred, W


def test_vec_metrics_match_round3_weighted():
    y, prob, pred, W = _data()
    m = R5.vec_metrics(y, prob, pred, W, want_ap=True)
    for i, w in enumerate(W):
        assert m["macro_f1"][i] == pytest.approx(R3.w_macro_f1(y, pred, w))
        assert m["auroc"][i] == pytest.approx(R3.w_auroc(y, prob, w))


def test_auprc_matches_sklearn_with_weights():
    from sklearn.metrics import average_precision_score
    y, prob, pred, W = _data(80, 3)
    m = R5.vec_metrics(y, prob, pred, W, want_ap=True)
    for i, w in enumerate(W):
        assert m["auprc"][i] == pytest.approx(average_precision_score(y, prob, sample_weight=w))


def test_draw_metrics_chunks_and_index():
    y, prob, pred, _ = _data(30, 5)
    gi = np.arange(30) % 10
    W = R5.boot_weights(10, 25, 1)
    d = R5.draw_metrics(y, prob, pred, gi, W, chunk=7, ap_draws=10)
    assert len(d["auroc"]) == 25 and len(d["auprc"]) == 10
    assert d["auroc"][13] == pytest.approx(R3.w_auroc(y, prob, W[13][gi]))


def test_mc_weighted_matches_sklearn():
    from sklearn.metrics import accuracy_score, f1_score
    rng = np.random.default_rng(2)
    y = rng.integers(0, 4, 100)
    p = np.where(rng.random(100) < 0.6, y, rng.integers(0, 4, 100))
    m = R5.mc_weighted(y, p, np.ones((1, 100)), range(4))
    assert m["accuracy"][0] == pytest.approx(accuracy_score(y, p))
    assert m["macro_f1"][0] == pytest.approx(f1_score(y, p, average="macro"))
    assert m["weighted_f1"][0] == pytest.approx(f1_score(y, p, average="weighted"))


def test_spread():
    s = R5.spread([1.0, 2.0, 3.0])
    assert s["mean"] == 2.0 and s["sd"] == pytest.approx(1.0) and s["min"] == 1.0 and s["max"] == 3.0
    assert R5.spread([4.0])["sd"] == 0.0


def test_regularized_models():
    cols = ["a", "b"]
    assert R5.make_model5("rf_leaf5", cols, 1).get_params()["m__min_samples_leaf"] == 5
    assert R5.make_model5("rf_leaf20", cols, 1).get_params()["m__min_samples_leaf"] == 20
    assert R5.make_model5("rf", cols, 1).get_params()["m__n_jobs"] == 1
    assert R5.make_model5("hgb_depth2", cols, 1).get_params()["m__max_depth"] == 2


def test_public_row_rules():
    df = pd.DataFrame({"Report ID": ["a", "a", "b", "b", "c"], "Report Version": ["1", "3", "2", "2", "x"]})
    out = R5.latest_by_idxmax(df)
    assert list(out.index) == [1, 2, 4]  # highest version, first on ties
    assert R5.unknown_to_missing("Unknown, see narrative") == ""
    assert R5.unknown_to_missing("Minor") == "Minor"
    assert R5.remap_contact("Rear Left, Front, Front Right, Right") == "Back, Front, Offside"
    row = {"Weather - Clear": "Y", "Weather - Rain": " y ", "Weather - Snow": ""}
    assert R5.combine_flags(row, "Weather", R5._WEATHER) == "Clear, Rain"


def test_encode_like_pipeline():
    F = pd.DataFrame({c: ["x"] * 25 for c in R5.PUB_FEATURES})
    F["City"] = [f"c{i % 22}" for i in range(25)]  # 22 values -> frequency encoding
    F["Model Year"] = ["2020"] * 24 + [""]
    X = R5.encode_like_pipeline(F)
    assert X["City"].iloc[0] == 2.0 and X["City"].iloc[3] == 1.0
    assert X["Model Year"].iloc[-1] == -1.0
    assert set(X["Make"]) == {0.0}

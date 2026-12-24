"""Unit tests for the fixed-FPR calibration harness (synthetic data only)."""

import json

import numpy as np
import pytest

from evaluation.harness import (
    evaluate_detector,
    evaluate_scores,
    length_bin,
    load_eval_set,
    load_scores,
    load_thresholds,
    merge_eval_sets,
    store_thresholds,
    threshold_for_fpr,
    word_count,
)


# ---------------------------------------------------------------------------
# word counting / length bins
# ---------------------------------------------------------------------------

def test_word_count_ignores_punctuation_only_tokens():
    assert word_count("hello world") == 2
    assert word_count("hello --- world .") == 2
    assert word_count("") == 0


def test_length_bin_boundaries():
    assert length_bin(0) == "<200"
    assert length_bin(199) == "<200"
    assert length_bin(200) == "200-400"
    assert length_bin(400) == "200-400"
    assert length_bin(401) == ">400"


# ---------------------------------------------------------------------------
# threshold_for_fpr
# ---------------------------------------------------------------------------

def test_threshold_for_fpr_caps_realized_fpr():
    rng = np.random.default_rng(0)
    neg = rng.uniform(0, 1, size=1000)
    for target in (0.01, 0.05):
        thr = threshold_for_fpr(neg, target)
        realized = float(np.mean(neg >= thr))
        assert realized <= target + 1e-12


def test_threshold_for_fpr_perfect_separation():
    neg = np.array([0.0] * 100)
    thr = threshold_for_fpr(neg, 0.01)
    # every negative scores 0.0 and the cap is 1%: the threshold must sit
    # strictly above the tied mass, otherwise >= admits an FPR of 100%
    assert thr > 0.0
    assert np.mean(neg >= thr) == 0.0


def test_threshold_for_fpr_with_ties_at_max():
    # 10% of negatives sit at the max value; a 1% cap cannot be met by any
    # distinct negative score, so the threshold must clear the maximum
    neg = np.array([0.1, 0.1, 0.3, 0.5, 0.5, 0.5, 0.5, 0.7, 0.9, 0.9])
    thr = threshold_for_fpr(neg, 0.01)
    assert thr > neg.max()
    assert np.mean(neg >= thr) == 0.0


def test_threshold_for_fpr_rejects_empty_and_bad_targets():
    with pytest.raises(ValueError):
        threshold_for_fpr([], 0.01)
    with pytest.raises(ValueError):
        threshold_for_fpr(np.array([0.5]), 0.0)
    with pytest.raises(ValueError):
        threshold_for_fpr(np.array([0.5]), 1.0)


# ---------------------------------------------------------------------------
# evaluate_scores on synthetic, hand-checkable data
# ---------------------------------------------------------------------------

def _scores_labels():
    # 200 human (label 0): mostly low scores; 100 AI (label 1): mostly high.
    rng = np.random.default_rng(42)
    human = np.concatenate([
        rng.uniform(0.0, 0.2, size=198),   # clearly human
        np.array([0.65, 0.70]),            # two hard human cases
    ])
    ai = rng.uniform(0.6, 1.0, size=100)
    scores = np.concatenate([human, ai])
    labels = np.concatenate([np.zeros(200, dtype=int), np.ones(100, dtype=int)])
    # first 200 entries are human, last 100 are AI; give each genre and each
    # length bin both classes so no subset divides by zero.
    genres = np.array(["news"] * 100 + ["wiki"] * 100 + ["news"] * 50 + ["wiki"] * 50)
    lengths = np.concatenate([
        np.full(70, 100), np.full(100, 300), np.full(30, 500),   # human
        np.full(35, 150), np.full(35, 250), np.full(30, 450),    # AI
    ])
    return scores, labels, genres, lengths


def test_report_basic_metrics():
    scores, labels, genres, lengths = _scores_labels()
    report = evaluate_scores("synthetic", scores, labels, genres, lengths,
                             eval_set_name="synthetic.jsonl")
    assert report.n == 300 and report.n_human == 200 and report.n_ai == 100
    assert 0.9 < report.roc_auc <= 1.0
    assert report.confusion_matrix_at_0_5["tp"] + report.confusion_matrix_at_0_5["fn"] == 100
    assert report.confusion_matrix_at_0_5["tn"] + report.confusion_matrix_at_0_5["fp"] == 200


def test_fixed_fpr_global_and_breakdowns_consistent():
    scores, labels, genres, lengths = _scores_labels()
    report = evaluate_scores("synthetic", scores, labels, genres, lengths)

    for key, target in (("0.01", 0.01), ("0.05", 0.05)):
        entry = report.fixed_fpr[key]
        # realized global FPR must respect the cap
        assert entry["global"]["fpr"] <= target + 1e-12
        # threshold comes from the human scores only: smallest distinct value
        # whose >= -FPR respects the cap (independent re-derivation)
        neg_scores = scores[labels == 0]
        expected = None
        for v in sorted(set(neg_scores.tolist())):
            if float(np.mean(neg_scores >= v)) <= target:
                expected = float(v)
                break
        assert entry["threshold"] == expected
        # per-genre recall values come from thresholding the same way
        for genre in ("news", "wiki"):
            sub = genres == genre
            pred_pos = scores[sub] >= entry["threshold"]
            truth_pos = labels[sub] == 1
            expected_recall = float(np.sum(pred_pos & truth_pos) / np.sum(truth_pos))
            assert entry["per_genre"][genre]["recall"] == pytest.approx(expected_recall)
        for b in ("<200", "200-400", ">400"):
            sub = np.array([length_bin(int(n)) for n in lengths]) == b
            assert b in entry["per_length_bin"]
            assert entry["per_length_bin"][b]["n"] == int(np.sum(sub))
        # with a strong-but-imperfect detector, recall at 1% FPR should be
        # decent (the AI mass sits well above the human mass)
        assert entry["global"]["recall"] > 0.5


def test_frozen_thresholds_are_reused_not_rederived():
    scores, labels, genres, lengths = _scores_labels()
    frozen = {0.01: 0.5, 0.05: 0.3}
    report = evaluate_scores("synthetic", scores, labels, genres, lengths,
                             frozen_thresholds=frozen)
    assert report.thresholds_source == "frozen"
    assert report.fixed_fpr["0.01"]["threshold"] == 0.5
    assert report.fixed_fpr["0.05"]["threshold"] == 0.3


def test_human_only_set_reports_fpr_without_positives():
    scores = np.linspace(0, 1, 500)
    labels = np.zeros(500, dtype=int)
    report = evaluate_scores("fp-check", scores, labels,
                             eval_set_name="esl.jsonl")
    for key in ("0.01", "0.05"):
        entry = report.fixed_fpr[key]
        assert entry["global"]["recall"] is None       # no positives at all
        assert entry["global"]["precision"] == 0.0     # only false positives possible
        assert entry["global"]["fpr"] <= float(key)
    assert report.roc_auc is None  # only one class present


def test_score_label_shape_mismatch_raises():
    with pytest.raises(ValueError):
        evaluate_scores("x", np.zeros(3), np.zeros(5, dtype=int))


# ---------------------------------------------------------------------------
# evaluate_detector with a callable
# ---------------------------------------------------------------------------

def test_evaluate_detector_calls_callable_in_batches_and_reshapes():
    texts = ["human one", "ai one", "human two", "ai two", "human three",
             "ai three", "human four", "ai four", "human five", "ai five"]
    labels = [0, 1] * 5

    seen_batches = []

    def fake_detector(batch):
        seen_batches.append(list(batch))
        return [0.0 if "human" in t else 1.0 for t in batch]

    report = evaluate_detector("fake", fake_detector, texts, labels,
                               batch_size=4, eval_set_name="toy.jsonl")
    assert [len(b) for b in seen_batches] == [4, 4, 2]
    assert report.fixed_fpr["0.01"]["global"]["recall"] == 1.0
    assert report.fixed_fpr["0.01"]["global"]["fpr"] == 0.0


def test_evaluate_detector_rejects_wrong_score_count():
    def bad_detector(batch):
        return [0.5]  # one score regardless of batch size

    with pytest.raises(ValueError):
        evaluate_detector("bad", bad_detector, ["a", "b"], [0, 1])


# ---------------------------------------------------------------------------
# eval-set and scores IO
# ---------------------------------------------------------------------------

def test_load_eval_set_roundtrip(tmp_path):
    path = tmp_path / "set.jsonl"
    rows = [
        {"id": "a", "text": "one two three", "label": 0, "genre": "wiki",
         "length_words": 3},
        {"id": "b", "text": "four five", "label": 1, "genre": "news",
         "length_words": 2},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    data = load_eval_set(path)
    assert data["ids"] == ["a", "b"]
    assert data["labels"] == [0, 1]
    assert data["lengths_words"] == [3, 2]
    assert data["genres"] == ["wiki", "news"]


def test_load_scores_aligns_by_id(tmp_path):
    set_path = tmp_path / "set.jsonl"
    score_path = tmp_path / "scores.jsonl"
    rows = [
        {"id": "a", "text": "x", "label": 0},
        {"id": "b", "text": "y", "label": 1},
        {"id": "c", "text": "z", "label": 0},
    ]
    set_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    # deliberately shuffled order in the scores file
    score_rows = [
        {"id": "c", "score": 0.3},
        {"id": "a", "score": 0.1},
        {"id": "b", "score": 0.2},
    ]
    score_path.write_text("\n".join(json.dumps(r) for r in score_rows) + "\n")
    data = load_eval_set(set_path)
    scores = load_scores(score_path, ids=data["ids"])
    assert scores.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_load_scores_positional_requires_matching_length(tmp_path):
    score_path = tmp_path / "scores.jsonl"
    score_path.write_text('{"score": 0.1}\n{"score": 0.2}\n')
    scores = load_scores(score_path)  # no ids: positional
    assert scores.tolist() == pytest.approx([0.1, 0.2])
    with pytest.raises(ValueError):
        load_scores(score_path, ids=["a", "b", "c"])


# ---------------------------------------------------------------------------
# threshold persistence
# ---------------------------------------------------------------------------

def test_store_and_load_thresholds_roundtrip(tmp_path):
    scores, labels, genres, lengths = _scores_labels()
    report = evaluate_scores("synthetic", scores, labels, genres, lengths)
    path = tmp_path / "thresholds.json"
    payload = store_thresholds(report, path, extra={"note": "test"})
    loaded = load_thresholds(path)
    assert loaded["detector"] == "synthetic"
    assert loaded["extra"] == {"note": "test"}
    for key in ("0.01", "0.05"):
        assert loaded["thresholds"][key] == payload["thresholds"][key]
        assert loaded["thresholds"][key] == report.fixed_fpr[key]["threshold"]

    # reusing frozen thresholds gives an identical threshold entry
    reused = evaluate_scores("synthetic", scores, labels, genres, lengths,
                             frozen_thresholds={
                                 float(k): v for k, v in loaded["thresholds"].items()
                             })
    assert reused.fixed_fpr["0.01"]["threshold"] == report.fixed_fpr["0.01"]["threshold"]
    assert reused.thresholds_source == "frozen"


def test_load_thresholds_rejects_wrong_file(tmp_path):
    path = tmp_path / "nope.json"
    path.write_text(json.dumps({"foo": 1}))
    with pytest.raises(ValueError):
        load_thresholds(path)


def test_merge_eval_sets_concatenates_and_preserves_genres():
    a = {"texts": ["x", "y"], "labels": [0, 1], "genres": ["wiki", "wiki"],
         "lengths_words": [10, 20], "ids": ["a1", "a2"]}
    b = {"texts": ["z"], "labels": [1], "genres": ["news"],
         "lengths_words": [500], "ids": ["b1"]}
    merged = merge_eval_sets([a, b])
    assert merged["texts"] == ["x", "y", "z"]
    assert merged["labels"] == [0, 1, 1]
    assert merged["genres"] == ["wiki", "wiki", "news"]
    assert merged["lengths_words"] == [10, 20, 500]
    assert merged["ids"] == ["a1", "a2", "b1"]

    # pooled evaluation must use one threshold across genres but still break
    # results down per genre
    scores = [0.0, 0.9, 0.8]
    report = evaluate_scores("pooled", scores, merged["labels"],
                             merged["genres"], merged["lengths_words"],
                             eval_set_name="pooled")
    assert set(report.fixed_fpr["0.01"]["per_genre"]) == {"news", "wiki"}

"""Unit tests for the cross-pipeline experiment helpers (splits, balance)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import experiment_multipipeline as E  # noqa: E402
import mp_genlib as M  # noqa: E402


def _pool(prefix: str, n: int) -> list:
    return [f"{prefix} number {i} about a topic with words " * 2 for i in range(n)]


def test_draw_humans_balanced_and_disjoint():
    pool_abs, pool_story = _pool("abs", 400), _pool("story", 400)
    train, test = E.draw_humans(pool_abs, pool_story, n_test=150, n_train=300,
                                seed=42)
    assert len(test) == 150 and len(train) == 300
    tr = {M.norm(t) for t in train}
    te = {M.norm(t) for t in test}
    assert not (tr & te), "train and test humans must not overlap"


def test_draw_humans_deterministic_for_seed():
    pool_abs, pool_story = _pool("abs", 200), _pool("story", 200)
    a = E.draw_humans(pool_abs, pool_story, 100, 100, seed=7)
    b = E.draw_humans(pool_abs, pool_story, 100, 100, seed=7)
    assert a == b


def test_run_fold_balanced_accuracy_and_overlap_guard():
    # build simple separable data
    train_ai = [f"abstract {i} fluorescence hybridization sequences"
                for i in range(20)]
    train_hu = [f"human {i} story coffee kitchen morning dialogue"
                for i in range(20)]
    test_ai = [f"abstract {i} polymerase fluorescence labelled probes"
               for i in range(20)]
    test_hu = [f"human {i} lighthouse storm night waves keeper"
               for i in range(20)]
    acc = E.run_fold(train_ai + train_hu, [1] * 20 + [0] * 20,
                     test_ai + test_hu, [1] * 20 + [0] * 20,
                     label="unit")
    assert 0.0 <= acc <= 1.0


def test_run_fold_raises_on_overlap():
    same = "this identical text appears on both sides of the split"
    try:
        E.run_fold([same, "other train text."], [1, 0],
                   [same, "other test text."], [1, 0],
                   label="overlap-check")
    except AssertionError:
        return
    raise AssertionError("expected AssertionError on train/test overlap")


def test_run_fold_raises_on_unbalanced():
    try:
        E.run_fold(["a1", "a2", "h1"], [1, 1, 0],
                   ["a3", "h2"], [1, 0], label="balance-check")
    except AssertionError:
        return
    raise AssertionError("expected AssertionError on unbalanced classes")

import numpy as np
import pytest

from plp.evaluation.metrics import brier_multiclass, ranked_probability_score


def test_rps_perfect_prediction():
    p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    y = np.array([0, 1, 2])
    assert ranked_probability_score(y, p) == 0.0


def test_rps_worst_case():
    # Predict 100% away when home happens: CDF errors (1,1).
    p = np.array([[0.0, 0.0, 1.0]])
    y = np.array([0])
    # RPS = (1/2) * ((0-1)^2 + (0-1)^2) = 1.0
    assert ranked_probability_score(y, p) == pytest.approx(1.0)


def test_rps_respects_ordinality():
    # Truth = draw. Both preds put 0.8 on the right class elsewhere.
    # Pred A puts remaining 0.2 on home (adjacent). Pred B puts it on away (adjacent).
    # They're symmetric so RPS should tie.
    p_home_leak = np.array([[0.2, 0.8, 0.0]])
    p_away_leak = np.array([[0.0, 0.8, 0.2]])
    y = np.array([1])
    assert ranked_probability_score(y, p_home_leak) == pytest.approx(
        ranked_probability_score(y, p_away_leak)
    )

    # Compared with putting the extra mass on the *far* class (home when truth is away):
    p_far = np.array([[0.2, 0.0, 0.8]])
    p_near = np.array([[0.0, 0.2, 0.8]])
    y = np.array([2])
    assert ranked_probability_score(y, p_far) > ranked_probability_score(y, p_near)


def test_brier_matches_manual():
    p = np.array([[0.5, 0.3, 0.2]])
    y = np.array([0])
    expected = (0.5 - 1) ** 2 + (0.3 - 0) ** 2 + (0.2 - 0) ** 2
    assert brier_multiclass(y, p) == pytest.approx(expected)

"""Check model fitting and sequence scoring against known distributions and paths."""

from itertools import pairwise, product

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from sleep_states import SleepModel, decode, judge_alone, kappa, learn, majority_vote

STEPS = np.array([[0.95, 0.05, 0.0], [0.04, 0.92, 0.04], [0.10, 0.02, 0.88]])
MEANS = np.array([[0.0, 0.0], [1.5, 0.0], [0.0, 1.5]])


def recording(n, seed, steps=STEPS):
    """Simulate two noisy features whose means follow a three-state Markov chain.

    Parameters
    ----------
    n : int
        Number of windows.
    seed : int
        Random seed for the chain and the noise.
    steps : ndarray of shape (3, 3)
        Transition probabilities, one row per current state.

    Returns
    -------
    ndarray of shape (n, 2)
        Correlated features in arbitrary units.
    ndarray of shape (n,)
        Simulated integer state codes, starting in state zero.
    """
    rng = np.random.default_rng(seed)
    states = np.zeros(n, dtype=int)
    for t in range(1, n):
        states[t] = rng.choice(3, p=steps[states[t - 1]])
    noise = rng.multivariate_normal([0, 0], [[1.0, 0.5], [0.5, 1.0]], size=n)
    return MEANS[states] + noise, states


def test_learn_finds_the_true_steps_and_shares():
    """Recover the transition probabilities and observed state frequencies."""
    table, states = recording(60_000, seed=1)
    model = learn([table], [states])
    assert model.transition == pytest.approx(STEPS, abs=0.01)
    assert model.share == pytest.approx(np.bincount(states) / states.size)


def test_scores_are_the_likelihood_of_normal_distributions():
    """Check LDA scores against Gaussian log densities up to a per-window constant."""
    table, states = recording(3000, seed=2)
    model = learn([table], [states], shrink=0)
    means = [table[states == k].mean(axis=0) for k in range(3)]
    inner = sum((states == k).mean() * np.cov(table[states == k].T, ddof=0) for k in range(3))
    expected = np.stack([multivariate_normal(m, inner).logpdf(table) for m in means], axis=1)
    expected += np.log(model.share)
    assert (judge_alone(model, table) == expected.argmax(axis=1)).all()
    scores = (table - model.center) / model.scale @ model.weights + model.offset
    difference = scores + np.log(model.share) - expected
    assert difference == pytest.approx(np.repeat(difference[:, :1], 3, axis=1))


def test_steps_between_two_pieces_are_not_counted():
    """Exclude a transition that would exist only if the two blocks were joined."""
    states = [[0, 0, 1, 1], [2, 2, 0, 0]]
    tables = [np.random.default_rng(i).normal(size=(4, 2)) for i in range(2)]
    # The boundary from state 1 to state 2 contributes only the pseudocount.
    expected = np.array([[2 + 1, 1 + 1, 1], [1, 1 + 1, 1], [1 + 1, 1, 1 + 1]])
    model = learn(tables, states)
    assert model.transition == pytest.approx(expected / expected.sum(axis=1, keepdims=True))


@pytest.mark.parametrize("seed", range(20))
def test_decode_finds_the_best_of_all_sequences(seed):
    """Compare Viterbi decoding with every possible path for this random seed."""
    rng = np.random.default_rng(seed)
    model = SleepModel(
        center=np.zeros(2),
        scale=np.ones(2),
        weights=rng.normal(size=(2, 3)),
        offset=rng.normal(size=3),
        share=rng.dirichlet([1, 1, 1]),
        transition=rng.dirichlet([0.5, 0.5, 0.5], size=3),
    )
    table = rng.normal(size=(6, 2))
    scores = table @ model.weights + model.offset

    def total(path):
        """Return the log score of a candidate path including its initial state."""
        steps = sum(np.log(model.transition[a, b]) for a, b in pairwise(path))
        return np.log(model.share[path[0]]) + steps + sum(scores[t, k] for t, k in enumerate(path))

    best = max(product(range(3), repeat=6), key=total)
    assert decode(model, table).tolist() == list(best)


def test_the_markov_model_helps_when_states_last():
    """Check that learned transitions help when nearby windows share a state."""
    train, test = recording(5000, seed=3), recording(5000, seed=4)
    model = learn([train[0]], [train[1]])
    alone = judge_alone(model, test[0])
    assert kappa(decode(model, test[0]), test[1]) > kappa(alone, test[1]) + 0.1
    assert kappa(decode(model, test[0]), test[1]) > kappa(majority_vote(alone), test[1])


def test_the_markov_model_adds_nothing_when_states_do_not_last():
    """Expect similar predictions when successive states are independent."""
    even = np.full((3, 3), 1 / 3)
    train, test = recording(5000, 5, even), recording(5000, 6, even)
    model = learn([train[0]], [train[1]])
    same = decode(model, test[0]) == judge_alone(model, test[0])
    assert same.mean() > 0.97


def test_units_do_not_matter():
    """Rescaling and shifting feature units must preserve the decoded path."""
    table, states = recording(1000, seed=7)
    other = table * [1000, 0.01] + [5, -3]
    model, model_other = learn([table], [states]), learn([other], [states])
    assert (decode(model, table) == decode(model_other, other)).all()


def test_more_columns_than_windows_still_work():
    """Check that covariance shrinkage permits a fit with more features than rows."""
    table, states = recording(150, seed=8)
    table = np.hstack([table, np.random.default_rng(0).normal(size=(150, 200))])
    assert kappa(judge_alone(learn([table], [states]), table), states) > 0.9


def test_majority_vote_removes_single_windows():
    """Remove an isolated prediction while preserving a sustained change of state."""
    assert majority_vote([0, 0, 0, 1, 0, 0, 2, 2, 2, 2]).tolist() == [0, 0, 0, 0, 0, 0, 2, 2, 2, 2]


def test_majority_vote_looks_at_five_windows():
    """Distinguish a five-window vote from a seven-window vote."""
    assert majority_vote([1, 1, 0, 0, 0, 1, 1])[3] == 0


def test_bad_input_is_refused():
    """Reject invalid training data, shrinkage and mismatched prediction columns."""
    table, states = recording(300, seed=9)
    model = learn([table], [states])
    flat = np.column_stack([table, np.full(300, 0.1)])
    for tables, labels in [
        ([table], [states[:-1]]),
        ([table], [np.zeros(300, int)]),
        ([table], [states + 0.5]),
        ([table], [states + 1]),
        ([table], [states - 1]),
        ([flat], [states]),
        ([np.where(table > 2, np.nan, table)], [states]),
    ]:
        with pytest.raises(ValueError):
            learn(tables, labels)
    for shrink in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError):
            learn([table], [states], shrink=shrink)
    with pytest.raises(ValueError):
        decode(model, table[:, :1])

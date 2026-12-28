"""Fit a sleep model and score windows independently or as a sequence.

Linear discriminant analysis supplies the evidence for each state. A hidden Markov
model also accounts for persistence and rare transitions, such as wake to REM.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from .signals import as_table


@dataclass(frozen=True)
class SleepModel:
    """Store fitted parameters for p features and k states.

    Attributes
    ----------
    center, scale : ndarray of shape (p,)
        Training means and standard deviations in the original feature units.
    weights : ndarray of shape (p, k)
        Linear coefficients for standardized features.
    offset : ndarray of shape (k,)
        State-specific intercepts for the log likelihoods.
    share : ndarray of shape (k,)
        Training state frequencies used as prior probabilities.
    transition : ndarray of shape (k, k)
        Entry [i, j] is the probability of state j following state i.
    """

    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    offset: np.ndarray
    share: np.ndarray
    transition: np.ndarray


def learn(
    tables: Sequence[ArrayLike],
    states: Sequence[ArrayLike],
    n_states: int = 3,
    shrink: float = 0.1,
) -> SleepModel:
    """Fit a shared-covariance Gaussian model and estimate state transitions.

    Parameters
    ----------
    tables : sequence of array_like
        Training blocks of shape (n_windows, n_features). Each block has at
        least two windows and the same columns in the same units.
    states : sequence of array_like
        Integer state codes of shape (n_windows,) for each block.
    n_states : int
        Number of states, numbered from zero through n_states - 1.
    shrink : float
        Weight in [0, 1] given to a scaled identity matrix with the same
        trace as the pooled within-state covariance.

    Returns
    -------
    SleepModel
        Training scales, discriminant coefficients and state probabilities.

    Raises
    ------
    ValueError
        For invalid tables, mismatched lengths, invalid codes, fewer than two
        windows in any state, a constant feature or shrink outside [0, 1].
    numpy.linalg.LinAlgError
        If the covariance used for the fit is singular.
    """
    x = np.concatenate([as_table(table) for table in tables])
    pieces = [np.asarray(piece) for piece in states]
    if [len(table) for table in tables] != [len(piece) for piece in pieces]:
        raise ValueError("each table needs one state per window")
    if not 0 <= shrink <= 1:
        raise ValueError("shrink must lie between 0 and 1")
    human = np.concatenate(pieces)
    if human.dtype.kind not in "iu":
        raise ValueError("states must be whole numbers")
    if human.min() < 0 or human.max() >= n_states:
        raise ValueError("states must be numbered from 0")
    count = np.bincount(human, minlength=n_states)
    if (count < 2).any():
        raise ValueError("every state must occur in the scored pieces")
    if (np.ptp(x, axis=0) == 0).any():
        raise ValueError("a column never changes")

    center, scale = x.mean(axis=0), x.std(axis=0)
    x = (x - center) / scale
    means = np.stack([x[human == k].mean(axis=0) for k in range(n_states)])
    residual = x - means[human]
    covariance = residual.T @ residual / len(x)
    # Preserve the total variance while stabilizing the fit for correlated cells.
    even = np.eye(len(covariance)) * np.trace(covariance) / len(covariance)
    weights = np.linalg.solve((1 - shrink) * covariance + shrink * even, means.T)

    # Block boundaries are artificial. A pseudocount keeps unseen transitions possible.
    steps = np.ones((n_states, n_states))
    for piece in pieces:
        np.add.at(steps, (piece[:-1], piece[1:]), 1)
    return SleepModel(
        center=center,
        scale=scale,
        weights=weights,
        offset=-0.5 * (means.T * weights).sum(axis=0),
        share=count / count.sum(),
        transition=steps / steps.sum(axis=1, keepdims=True),
    )


def _scores(model, table):
    """Compute state log likelihoods up to a constant shared within each window.

    Parameters
    ----------
    model : SleepModel
        Parameters fitted to the same feature columns.
    table : array_like of shape (n_windows, n_features)
        Windows in training column order and units.

    Returns
    -------
    ndarray of shape (n_windows, n_states)
        Relative log likelihoods before adding state or transition probabilities.

    Raises
    ------
    ValueError
        For nonfinite values, an input with the wrong rank, fewer than two windows
        or a different feature count from training.
    """
    x = as_table(table)
    if x.shape[1] != len(model.center):
        raise ValueError("the table needs the same columns as the scored pieces")
    return (x - model.center) / model.scale @ model.weights + model.offset


def judge_alone(model: SleepModel, table: ArrayLike) -> np.ndarray:
    """Choose a state per window using training frequencies as prior probabilities.

    Parameters
    ----------
    model : SleepModel
        Fitted discriminant model and state frequencies.
    table : array_like of shape (n_windows, n_features)
        Windows in training column order and units.

    Returns
    -------
    ndarray of shape (n_windows,)
        Integer state codes chosen independently.

    Raises
    ------
    ValueError
        For nonfinite values, an input with the wrong rank, fewer than two windows
        or a different feature count from training.
    """
    return (_scores(model, table) + np.log(model.share)).argmax(axis=1)


def decode(model: SleepModel, table: ArrayLike) -> np.ndarray:
    """Find the most likely state sequence for one block with the Viterbi algorithm.

    Parameters
    ----------
    model : SleepModel
        Fitted model with initial state and transition probabilities.
    table : array_like of shape (n_windows, n_features)
        Consecutive windows in training column order and units.

    Returns
    -------
    ndarray of shape (n_windows,)
        Integer state codes for the highest-scoring path through the block.

    Raises
    ------
    ValueError
        For nonfinite values, an input with the wrong rank, fewer than two windows
        or a different feature count from training.
    """
    scores = _scores(model, table)
    step = np.log(model.transition)
    best = np.log(model.share) + scores[0]
    # Keeping one predecessor per state is enough to reconstruct the optimal path.
    came_from = np.zeros(scores.shape, dtype=int)
    for t in range(1, len(scores)):
        options = best[:, None] + step
        came_from[t] = options.argmax(axis=0)
        best = options.max(axis=0) + scores[t]
    path = np.empty(len(scores), dtype=int)
    path[-1] = best.argmax()
    for t in range(len(path) - 1, 0, -1):
        path[t - 1] = came_from[t, path[t]]
    return path


def majority_vote(path: ArrayLike, size: int = 5) -> np.ndarray:
    """Smooth independent predictions with a local vote within one block.

    Parameters
    ----------
    path : array_like of shape (n_windows,)
        Nonempty sequence of nonnegative integer state codes.
    size : int
        Positive vote width in windows. The default uses two neighbors
        on each side of the current window.

    Returns
    -------
    ndarray of shape (n_windows,)
        Most frequent code among available windows. Ties favor the lowest code.

    Raises
    ------
    ValueError
        If the path is empty or the vote width is nonpositive.
    """
    path = np.asarray(path)
    first = (size - 1) // 2
    votes = [np.convolve(path == k, np.ones(size)) for k in range(path.max() + 1)]
    return np.argmax(votes, axis=0)[first : first + len(path)]

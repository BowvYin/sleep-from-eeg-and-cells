"""Measure agreement between state sequences and test cell activity by state."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .signals import as_table


def kappa(a: ArrayLike, b: ArrayLike) -> float:
    """Compute Cohen's kappa for two sequences of categorical labels.

    Parameters
    ----------
    a, b : array_like of shape (n_windows,)
        State labels aligned by window.

    Returns
    -------
    float
        Chance-corrected agreement. A value of one means perfect agreement
        and zero means agreement expected from the marginal frequencies.

    Raises
    ------
    ValueError
        If the sequences are empty, differ in shape, are not one-dimensional
        or both contain only the same single state.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("expected two sequences of the same length")
    names = np.union1d(a, b)
    expected = sum((a == name).mean() * (b == name).mean() for name in names)
    if expected == 1:
        raise ValueError("both sequences hold one and the same state only")
    return float(((a == b).mean() - expected) / (1 - expected))


def shift_test(cells: ArrayLike, inside: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Compare each cell's activity inside and outside a state by circular shifts.

    Parameters
    ----------
    cells : array_like of shape (n_windows, n_cells)
        Drift-corrected activity in dF/F units.
    inside : array_like of bool, shape (n_windows,)
        True for windows in the state of interest.

    Returns
    -------
    effect : ndarray of shape (n_cells,)
        Mean dF/F inside the state minus mean dF/F outside it.
    p : ndarray of shape (n_cells,)
        Two-sided fraction of shifts at least as extreme as the observed
        difference, including the unshifted alignment.

    Raises
    ------
    ValueError
        For a nonfinite cell matrix, fewer than two rows or an input with
        the wrong rank. The mask must have one Boolean per row and include
        both True and False.

    Notes
    -----
    Shifting the mask preserves temporal dependence within each series.
    Under the null, every circular alignment must be equally plausible.
    """
    cells, inside = as_table(cells), np.asarray(inside)
    n = len(cells)
    if inside.dtype != bool or inside.shape != (n,) or inside.all() or not inside.any():
        raise ValueError("expected one True or False per window, with both present")
    centered = cells - cells.mean(axis=0)
    # Circular correlation gives all offsets without building a mask for each shift.
    member = np.fft.rfft(inside.astype(float))[:, None]
    sums = np.fft.irfft(np.fft.rfft(centered, axis=0) * member.conj(), n, axis=0)
    effect = sums[0] * n / (inside.sum() * (n - inside.sum()))
    nearly = 1e-9 * np.abs(sums).max(axis=0)  # Count ties despite FFT roundoff.
    p = (np.abs(sums) >= np.abs(sums[0]) - nearly).mean(axis=0)
    return effect, p


def fdr(p_values: ArrayLike) -> np.ndarray:
    """Adjust a family of p-values with the Benjamini-Hochberg procedure.

    Parameters
    ----------
    p_values : array_like of shape (n_tests,)
        Unadjusted p-values for one family of tests.

    Returns
    -------
    ndarray of shape (n_tests,)
        Adjusted p-values in input order, capped at one.

    Raises
    ------
    ValueError
        If the input is empty, is not one-dimensional or contains a value
        outside [0, 1] or a nonfinite value.

    Notes
    -----
    False discovery rate control assumes independence or suitable positive
    dependence among tests.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or p.size == 0 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("expected a list of p-values between 0 and 1")
    order = np.argsort(p)
    scaled = p[order] * p.size / np.arange(1, p.size + 1)
    corrected = np.empty_like(p)
    # A larger raw p-value must never receive a smaller adjusted value.
    corrected[order] = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1)
    return corrected

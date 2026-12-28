"""Compute windowed EEG features and remove slow drift from cell traces."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import median_filter

# Delta, theta, sigma and beta in Hz. Adjacent bands share an edge but never a bin.
EEG_BANDS = ((1.0, 4.0), (5.0, 9.0), (9.0, 15.0), (15.0, 30.0))


def as_table(values: ArrayLike) -> np.ndarray:
    """Convert a feature matrix to floating point for filtering or scoring.

    Parameters
    ----------
    values : array_like of shape (n_windows, n_features)
        Each column retains its own units.

    Returns
    -------
    ndarray
        Float matrix of the same shape.

    Raises
    ------
    ValueError
        If the input is not two-dimensional, has fewer than two rows or contains
        nonfinite values.
    """
    table = np.asarray(values, dtype=float)
    if table.ndim != 2 or len(table) < 2 or not np.isfinite(table).all():
        raise ValueError("expected a table of finite numbers, one row per time window")
    return table


def band_power(
    signal: ArrayLike,
    rate: float,
    window: float,
    bands: Sequence[tuple[float, float]] = EEG_BANDS,
) -> np.ndarray:
    """Compute natural log EEG power in each band for complete, consecutive windows.

    Parameters
    ----------
    signal : array_like of shape (n_samples,)
        One channel in the source amplitude units.
    rate : float
        Samples per second.
    window : float
        Seconds per window, rounded to the nearest whole sample.
    bands : sequence of (float, float)
        Lower (inclusive) and upper (exclusive) frequency limits in Hz.
        Each pair must satisfy 0 < low < high <= rate / 2.

    Returns
    -------
    ndarray of shape (n_windows, n_bands)
        Natural log of the mean squared Fourier magnitude in each band, in
        arbitrary power units. Any incomplete trailing window is discarded.

    Raises
    ------
    ValueError
        If the signal is not one-dimensional, a window has fewer than two
        samples or no full window fits. Also raised for flat or nonfinite
        windows, invalid band limits, empty bands or nonpositive band power.
    """
    signal = np.asarray(signal, dtype=float)
    size = round(window * rate)
    if signal.ndim != 1 or not 2 <= size <= signal.size:
        raise ValueError("expected one channel that holds at least one window")
    if any(not 0 < low < high <= rate / 2 for low, high in bands):
        raise ValueError("each band must lie between zero and half the sampling rate")
    pieces = signal[: signal.size // size * size].reshape(-1, size)
    if not np.isfinite(pieces).all() or (np.ptp(pieces, axis=1) == 0).any():
        raise ValueError("the signal has gaps or is flat for a whole window")
    frequency = np.fft.rfftfreq(size, 1 / rate)
    columns = [(frequency >= low) & (frequency < high) for low, high in bands]
    if not all(column.any() for column in columns):
        raise ValueError("a band holds no frequency: use longer windows or a wider band")
    # Tapering limits leakage from discontinuities at the window edges.
    taper = np.hanning(size)
    table = np.empty((len(pieces), len(bands)))
    for i, piece in enumerate(pieces):
        power = np.abs(np.fft.rfft((piece - piece.mean()) * taper)) ** 2
        table[i] = [power[column].mean() for column in columns]
    if not (table > 0).all():
        raise ValueError("a band without any power has no logarithm")
    return np.log(table)


def remove_drift(cells: ArrayLike, windows: int = 361) -> np.ndarray:
    """Subtract a running median from each cell to reduce slow fluorescence drift.

    Parameters
    ----------
    cells : array_like of shape (n_windows, n_cells)
        Mean dF/F per window, with one column per cell.
    windows : int
        Median filter width in windows. The default spans about an hour at
        10 seconds per window. The nearest value extends each edge.

    Returns
    -------
    ndarray of shape (n_windows, n_cells)
        Residual activity in the original dF/F units.

    Raises
    ------
    ValueError
        For nonfinite values, fewer than two rows or an input with the wrong rank.
    """
    cells = as_table(cells)
    return cells - median_filter(cells, size=(windows, 1), mode="nearest")

"""Check EEG band power and drift removal with signals of known shape and scale."""

import numpy as np
import pytest

from sleep_states import EEG_BANDS, band_power, remove_drift

RATE = 200
TIME = np.arange(60 * RATE) / RATE


@pytest.mark.parametrize("hertz, band", [(2.05, 0), (7.05, 1), (12.05, 2), (20.05, 3)])
def test_a_rhythm_shows_up_in_its_own_band_only(hertz, band):
    """Check that an off-bin sinusoid in Hz dominates its expected band."""
    table = band_power(np.sin(2 * np.pi * hertz * TIME), RATE, 10)
    assert table.shape == (6, len(EEG_BANDS))
    others = np.delete(table, band, axis=1)
    assert (table[:, [band]] - others > 7).all()  # Log power difference above log(1000).


def test_power_grows_with_the_square_of_the_signal():
    """Tripling amplitude should multiply linear power by nine."""
    noise = np.random.default_rng(0).normal(size=TIME.size)
    assert band_power(3 * noise, RATE, 10) - band_power(noise, RATE, 10) == pytest.approx(np.log(9))


def test_a_constant_shift_changes_nothing_and_an_incomplete_window_is_left_out():
    """Check removal of a DC offset and exclusion of a partial final window."""
    noise = np.random.default_rng(0).normal(size=TIME.size)
    table = band_power(noise, RATE, 10)
    assert band_power(noise + 50, RATE, 10) == pytest.approx(table)
    assert band_power(noise[:-1], RATE, 10) == pytest.approx(table[:-1])


@pytest.mark.parametrize(
    "signal, window, bands",
    [
        (np.full(TIME.size, 0.1), 10, EEG_BANDS),
        (np.where(TIME == 5, np.nan, TIME), 10, EEG_BANDS),
        (np.ones((2, 100)), 10, EEG_BANDS),
        (TIME, 100, EEG_BANDS),
        (np.sin(TIME), 10, [(50, 150)]),  # Upper limit exceeds Nyquist.
        (np.sin(TIME), 10, [(4, 1)]),
        (np.sin(TIME), 1, [(1.2, 1.8)]),  # No Fourier bin falls in this interval.
    ],
)
def test_band_power_refuses_bad_input(signal, window, bands):
    """Reject invalid samples, window lengths in seconds and band limits in Hz."""
    with pytest.raises(ValueError):
        band_power(signal, RATE, window, bands)


def test_band_power_refuses_a_window_without_power():
    """Reject zero band power even when the original samples vary."""
    # Only the two endpoints vary, and the taper sets both to zero.
    with pytest.raises(ValueError, match="without any power"):
        band_power(np.tile([1.0, 0.0, 0.0, -1.0], 3), rate=4, window=1, bands=[(1, 2)])


def test_remove_drift_takes_out_slow_changes_and_keeps_short_ones():
    """Preserve a brief burst on a slowly varying baseline."""
    drift = np.linspace(0, 5, 2000)
    burst = np.zeros(2000)
    burst[1000:1020] = 2
    clean = remove_drift((drift + burst)[:, None])[:, 0]
    middle = slice(200, -200)
    assert clean[middle] == pytest.approx(burst[middle], abs=0.1)


def test_remove_drift_treats_each_cell_on_its_own():
    """Other columns must have no effect on a cell's running median."""
    cells = np.random.default_rng(0).normal(size=(800, 3))
    together = remove_drift(cells)
    assert together[:, [1]] == pytest.approx(remove_drift(cells[:, [1]]))

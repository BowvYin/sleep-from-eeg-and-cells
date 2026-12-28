"""Check agreement, circular shifts and multiple testing against reference calculations."""

import numpy as np
import pytest

from sleep_states import fdr, kappa, shift_test


def smooth_noise(rng, n, columns):
    """Use rng to return (n, columns) noise with correlated neighboring windows."""
    noise = rng.normal(size=(n, columns))
    for t in range(1, n):
        noise[t] += 0.9 * noise[t - 1]
    return noise


def blocks(rng, n):
    """Use rng to return a length-n Boolean mask with alternating runs of random length."""
    return np.concatenate([np.full(rng.integers(5, 40), i % 2 == 0) for i in range(n)])[:n]


def test_kappa_of_a_worked_example():
    """Check chance correction, symmetry and perfect agreement."""
    # The marginal frequencies give 0.5 expected agreement versus 0.7 observed.
    a = [0] * 50 + [1] * 50
    b = [0] * 40 + [1] * 10 + [0] * 20 + [1] * 30
    assert kappa(a, b) == pytest.approx(0.4)
    assert kappa(b, a) == pytest.approx(0.4)
    assert kappa(a, a) == 1


def test_shift_test_equals_shifting_by_hand():
    """Match the FFT calculation to a direct comparison at every circular shift."""
    rng = np.random.default_rng(0)
    cells, inside = smooth_noise(rng, 200, 4), blocks(rng, 200)
    effect, p = shift_test(cells, inside)

    def difference(member):
        """Return the mean difference per cell for this Boolean window mask."""
        return cells[member].mean(axis=0) - cells[~member].mean(axis=0)

    shifted = np.stack([difference(np.roll(inside, k)) for k in range(200)])
    assert effect == pytest.approx(difference(inside))
    assert p == pytest.approx((np.abs(shifted) >= np.abs(effect) - 1e-9).mean(axis=0))


def test_shift_test_rarely_finds_a_link_that_is_not_there():
    """Check the null rejection rate for independent, temporally correlated series."""
    rng = np.random.default_rng(1)
    p = [shift_test(smooth_noise(rng, 500, 5), blocks(rng, 500))[1] for _ in range(100)]
    assert 0.02 < (np.concatenate(p) < 0.05).mean() < 0.08


@pytest.mark.parametrize("sign", [1, -1])
def test_shift_test_finds_a_real_link_in_both_directions(sign):
    """Recover the sign and significance of a simulated state effect."""
    rng = np.random.default_rng(2)
    inside = blocks(rng, 2000)
    cells = smooth_noise(rng, 2000, 2)
    cells[:, 0] += sign * 2.0 * inside
    effect, p = shift_test(cells, inside)
    assert np.sign(effect[0]) == sign
    assert p[0] < 0.005 < p[1]


def test_fdr_of_a_worked_example():
    """Check adjusted values in the original order and the upper bound of one."""
    # The ranked values 0.08 and 0.06 must both become 0.06 to preserve order.
    assert fdr([0.5, 0.01, 0.045, 0.04]) == pytest.approx([0.5, 0.04, 0.06, 0.06])
    assert fdr([0.9, 1.0]).max() <= 1


def test_bad_input_is_refused():
    """Reject invalid masks, p-values and label pairs with undefined kappa."""
    cells = np.random.default_rng(0).normal(size=(10, 2))
    for inside in (np.zeros(10, bool), np.ones(10, bool), np.ones(9, bool), np.arange(10) % 2):
        with pytest.raises(ValueError):
            shift_test(cells, inside)
    for values in ([], [0.5, 1.5], [np.nan]):
        with pytest.raises(ValueError):
            fdr(values)
    for a, b in (([], []), ([0, 1], [0]), ([1, 1], [1, 1])):
        with pytest.raises(ValueError):
            kappa(a, b)

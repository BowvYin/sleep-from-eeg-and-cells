"""Check fold isolation, scoring metrics and consistency with the saved results."""

import json
from pathlib import Path

import numpy as np
import pytest

import demo
from sleep_states import kappa, majority_vote

ROOT = Path(__file__).parent.parent
SAVED = json.loads((ROOT / "results" / "results.json").read_text())
MICE = SAVED["mice"]


def per_mouse(signal, measure, method=demo.MARKOV):
    """Return one saved score per mouse."""
    return np.array([mouse["scores"][signal][method][measure] for mouse in MICE])


def same(fresh, saved):
    """Compare nested results, allowing small floating-point differences between platforms."""
    if isinstance(saved, dict):
        return fresh.keys() == saved.keys() and all(same(fresh[key], saved[key]) for key in saved)
    if isinstance(saved, list):
        return len(fresh) == len(saved) and all(map(same, fresh, saved))
    if isinstance(saved, float):
        return fresh == pytest.approx(saved, abs=0.002)
    return fresh == saved


def in_every_fold(table):
    """Reuse one feature matrix in all folds when no drift filtering is needed."""
    return [table] * demo.N_FOLDS


@pytest.mark.parametrize("count", [0, demo.N_FOLDS - 1, demo.N_FOLDS + 1])
def test_cross_validation_requires_every_fold(count):
    """Reject incomplete or extra fold tables before allocating predictions."""
    human = np.arange(2 * demo.PIECE) % 3
    with pytest.raises(ValueError, match=f"exactly {demo.N_FOLDS} fold tables"):
        demo.cross_validate([np.eye(3)[human]] * count, human)


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("rows", "row per reference state"),
        ("rank", "row per reference state"),
        ("columns", "same nonempty feature columns"),
        ("empty features", "same nonempty feature columns"),
    ],
)
def test_cross_validation_names_the_misaligned_part(kind, message):
    """Each misalignment must be refused by its own check."""
    human = np.arange(2 * demo.PIECE) % 3
    table = np.eye(3)[human]
    tables = in_every_fold(table)
    if kind == "empty features":
        tables = in_every_fold(table[:, :0])
    else:
        tables[0] = {"rows": table[:-1], "rank": table[:, 0], "columns": table[:, :2]}[kind]
    with pytest.raises(ValueError, match=message):
        demo.cross_validate(tables, human)


@pytest.mark.parametrize("shape", [(0,), (2, demo.PIECE)])
def test_cross_validation_requires_a_sequence_of_states(shape):
    """Reject an empty or two-dimensional reference before any table is read."""
    table = np.eye(3)[np.arange(2 * demo.PIECE) % 3]
    with pytest.raises(ValueError, match="nonempty sequence of reference states"):
        demo.cross_validate(in_every_fold(table), np.zeros(shape, dtype=int))


def test_cross_validation_requires_a_training_block():
    """A single held-out block leaves no data on which to fit."""
    human = np.arange(demo.PIECE) % 3
    with pytest.raises(ValueError, match="at least two blocks"):
        demo.cross_validate(in_every_fold(np.eye(3)[human]), human)


def test_a_piece_is_scored_without_its_own_human_scoring():
    """Changing held-out labels must leave predictions for that block unchanged."""
    rng = np.random.default_rng(0)
    human = np.repeat(rng.integers(0, 3, 100), 18)
    table = in_every_fold(np.eye(3)[human] + rng.normal(size=(human.size, 3)))
    before = demo.cross_validate(table, human)
    piece = slice(3 * demo.PIECE, 4 * demo.PIECE)
    changed = human.copy()
    changed[piece] = (changed[piece] + 1) % 3
    after = demo.cross_validate(table, changed)
    for method in demo.METHODS:
        assert (before[method][piece] == after[method][piece]).all()
        assert not (before[method] == after[method]).all()


def test_the_signal_of_a_held_out_piece_stays_out_of_the_other_pieces():
    """A perturbation in a held-out block must stay out of training medians."""
    cells = np.random.default_rng(2).normal(size=(12 * demo.PIECE, 2)).cumsum(axis=0)
    piece = slice(7 * demo.PIECE, 8 * demo.PIECE)
    changed = cells.copy()
    changed[piece] += 100 * np.sin(np.arange(demo.PIECE))[:, None]
    before, after = (demo.drift_free_folds(table)[7 % demo.N_FOLDS] for table in (cells, changed))
    others = np.delete(np.arange(len(cells)), piece)
    assert (before[others] == after[others]).all()
    assert (before[piece] != after[piece]).any()
    assert np.abs(before).mean() < np.abs(cells - cells.mean(axis=0)).mean() / 2


def test_the_squares_are_scaled_without_the_held_out_piece():
    """Only training rows may set the scale, and each pair of columns appears once."""
    eeg = np.random.default_rng(3).normal(size=(12 * demo.PIECE, 3))
    piece, fold = slice(7 * demo.PIECE, 8 * demo.PIECE), 7 % demo.N_FOLDS
    changed = eeg.copy()
    changed[piece] = 50 * changed[piece] + 10
    before, after = (demo.squared_folds(table)[fold] for table in (eeg, changed))
    others = np.delete(np.arange(len(eeg)), piece)
    assert (before[others] == after[others]).all()
    assert (before[piece] != after[piece]).all()
    training = np.delete(eeg, np.r_[2 * demo.PIECE : 3 * demo.PIECE, piece], axis=0)
    a, b, c = ((eeg - training.mean(axis=0)) / training.std(axis=0)).T
    assert before == pytest.approx(np.stack([a * a, a * b, a * c, b * b, b * c, c * c], axis=1))


@pytest.mark.parametrize("extra", [0, 1, 4, 5, 6])
def test_every_window_gets_a_state_when_the_last_piece_is_short(extra):
    """Check complete, nonoverlapping coverage for each tail length in windows."""
    n = 10 * demo.PIECE + extra
    human = np.arange(n) // 20 % 3
    found = demo.cross_validate(
        in_every_fold(np.eye(3)[human] + 0.01 * np.eye(3)[human - 1]), human
    )
    for path in found.values():
        assert path.shape == (n,)
        assert np.isin(path, (0, 1, 2)).all()
    covered = np.concatenate([np.arange(n)[piece] for piece in demo.cut(n)])
    assert (covered == np.arange(n)).all()


def test_each_method_goes_under_its_own_name():
    """Identify the vote by reconstruction and the HMM by its score on persistent states."""
    rng = np.random.default_rng(1)
    human = np.repeat(rng.integers(0, 3, 100), 18)
    table = np.eye(3)[human] + 1.2 * rng.normal(size=(human.size, 3))
    found = demo.cross_validate(in_every_fold(table), human)
    alone, vote, model = (found[name] for name in ("alone", "majority vote", "hidden Markov model"))
    for start in range(0, human.size, demo.PIECE):
        piece = slice(start, start + demo.PIECE)
        assert (vote[piece] == majority_vote(alone[piece])).all()
    assert kappa(model, human) > kappa(vote, human) > kappa(alone, human)


def test_compare_on_a_worked_example():
    """Use distinct denominators for accuracy, REM recall and REM precision."""
    human = np.array([0, 2, 2, 2, 1, 0])
    found = np.array([0, 2, 2, 1, 2, 2])
    result = demo.compare(found, human)
    assert result["right"] == 3 / 6
    assert result["rem_found"] == 2 / 3
    assert result["rem_right"] == 2 / 4


def test_a_share_of_nothing_is_a_dash():
    """Distinguish zero recall from undefined precision when no REM is called."""
    human, found = np.array([0, 1, 2, 2]), np.array([0, 1, 1, 0])
    assert demo.compare(found, human)["rem_found"] == 0
    assert demo.compare(found, human)["rem_right"] is None
    assert demo.compare(human, found)["rem_found"] is None
    scores = {
        signal: {m: demo.compare(found, human) for m in demo.METHODS} for signal in demo.SIGNALS
    }
    assert demo.results_table([{"scores": scores}]).endswith("| 0% | — |")


def test_every_window_of_a_bout_is_shaded():
    """Include single windows and runs touching either end of the plotted interval."""
    inside = np.array([True, False, True, True, False, False, True])
    assert demo.bouts(inside) == [(0, 1), (2, 2), (6, 1)]
    assert demo.bouts(~inside) == [(1, 1), (4, 2)]


def test_the_data_match_the_publication():
    """Check cell counts and whole hours against the first parts in the 2025 data paper."""
    for mouse, n_cells, hours in zip(demo.MICE, (117, 60, 85, 152, 112), (25, 11, 11, 12, 24)):
        data, human = demo.load(mouse)
        assert data["cells"].shape == (len(human), n_cells)
        assert int(len(human) * demo.WINDOW / 3600) == hours
        assert set(human) == {0, 1, 2}


def test_the_recordings_show_what_is_known_about_sleep():
    """Check the ordering of cell means and the NREM increase in delta power."""
    for mouse in MICE:
        facts = mouse["known_facts"]
        wake, nrem, rem = facts["cell_activity"]
        assert rem > wake > nrem
        assert facts["delta_power_to_wake"][1] > 3


def test_the_demo_reproduces_the_saved_results_in_the_chosen_folder(tmp_path, capsys):
    """Run every mouse once, write only to --output-dir and match results.json."""
    reference = ROOT / "results"
    before = {path.name: path.read_bytes() for path in reference.iterdir()}
    demo.main(["--output-dir", str(tmp_path)])
    assert {path.name for path in tmp_path.iterdir()} == {"results.json", "sleep.png"}
    assert before == {path.name: path.read_bytes() for path in reference.iterdir()}
    fresh = json.loads((tmp_path / "results.json").read_text())
    assert fresh["settings"] == SAVED["settings"]
    assert same(fresh["mice"], SAVED["mice"])
    assert demo.results_table(MICE) in capsys.readouterr().out


def test_the_readme_shows_the_saved_results():
    """Require the generated table and the pooled REM cell count in the README."""
    readme = (ROOT / "README.md").read_text()
    assert demo.results_table(MICE) in readme
    more_in_rem = sum(mouse["cells_more_active_in"]["REM"] for mouse in MICE)
    all_cells = sum(mouse["cells"] for mouse in MICE)
    assert f"{more_in_rem} of {all_cells} cells" in readme


def test_what_the_readme_says_about_every_mouse():
    """Check the reported within-mouse comparisons before rounding."""

    def scores(signal, method=demo.MARKOV):
        """Return one kappa per mouse for the selected signals and scoring rule."""
        return np.array([mouse["scores"][signal][method]["kappa"] for mouse in MICE])

    assert (scores("EEG + cells") > scores("EEG")).all()
    assert (scores("EEG + cells") > scores("EEG + cells", demo.ALONE)).all()
    assert (scores("EEG + cells") > scores("EEG + cells", demo.MAJORITY)).all()
    assert (scores("all three") > scores("EEG + muscle")).all()
    assert (scores("all three") > scores("EEG + cells")).sum() == 4


def test_the_readme_headline_and_findings_match_the_saved_results():
    """Rebuild the README sentences that carry numbers outside the table."""
    readme = (ROOT / "README.md").read_text()

    def mean(signal, measure):
        """Average one hidden Markov model score across mice."""
        return demo.average(MICE, signal, demo.MARKOV, measure)

    pairs = ("EEG", "EEG + cells"), ("EEG with squares", "EEG with squares + cells")
    (recall, precision, agreement), (recall_2, precision_2, agreement_2) = (
        [
            [demo.percent(mean(signal, "rem_found")) for signal in pair],
            [demo.percent(mean(signal, "rem_right")) for signal in pair],
            [f"{mean(signal, 'kappa'):.2f}" for signal in pair],
        ]
        for pair in pairs
    )
    assert (
        f"REM precision from **{precision[0]} to {precision[1]}** "
        f"and kappa from **{agreement[0]} to {agreement[1]}**"
    ) in readme
    assert (
        f"({precision_2[0]} to {precision_2[1]} and {agreement_2[0]} to {agreement_2[1]})" in readme
    )
    assert (
        f"REM recall rose from {recall[0]} to {recall[1]} with the cells, "
        f"but the stronger EEG model reached {recall_2[0]} without them."
    ) in readme
    for eeg, with_cells in pairs:
        for measure in ("kappa", "rem_right"):
            assert (per_mouse(with_cells, measure) > per_mouse(eeg, measure)).all()
        assert (per_mouse(with_cells, "rem_found") > per_mouse(eeg, "rem_found")).sum() == 4
    assert "improved kappa and REM precision in every mouse" in readme
    means = {signal: demo.average(MICE, signal, demo.MARKOV, "kappa") for signal in demo.SIGNALS}
    assert max(means, key=means.get) == "all three"
    assert f"highest mean kappa ({means['all three']:.2f})" in readme


def test_the_results_page_shows_the_saved_numbers():
    """Rebuild every row of the three per-mouse tables in docs/results.md."""
    page = (ROOT / "docs" / "results.md").read_text()
    for mouse in MICE:
        number = mouse["mouse"]
        for signal, by_method in mouse["scores"].items():
            kappas = " | ".join(f"{by_method[method]['kappa']:.3f}" for method in demo.METHODS)
            markov = by_method[demo.MARKOV]
            shares = " | ".join(f"{markov[m]:.1%}" for m in ("right", "rem_found", "rem_right"))
            assert f"| {number} | {signal} | {kappas} | {shares} |" in page
        curve = mouse["kappa_by_number_of_cells"]
        middle = [f"{curve[str(n)]:.3f}" if str(n) in curve else "—" for n in demo.N_CELLS]
        ends = mouse["scores"]["EEG"][demo.MARKOV]["kappa"], curve[str(mouse["cells"])]
        assert f"| {number} | {' | '.join([f'{ends[0]:.3f}', *middle, f'{ends[1]:.3f}'])} |" in page
        facts = mouse["known_facts"]
        ratio = " / ".join(f"{value:.2f}" for value in facts["theta_to_delta"])
        activity = " / ".join(f"{value:.3f}" for value in facts["cell_activity"])
        counts = " / ".join(str(mouse["cells_more_active_in"][state]) for state in demo.STATES)
        delta = f"{facts['delta_power_to_wake'][1]:.2f}"
        assert f"| {number} | {delta} | {ratio} | {activity} | {counts} |" in page


def test_the_experiment_page_shows_the_saved_recordings():
    """Rebuild every row of the recording table in docs/experiment.md."""
    page = (ROOT / "docs" / "experiment.md").read_text()
    for mouse in MICE:
        windows = round(mouse["hours"] * 3600 / demo.WINDOW)
        shares = " | ".join(f"{mouse['share'][state]:.0%}" for state in demo.STATES)
        minutes = round(mouse["share"]["REM"] * windows * demo.WINDOW / 60)
        row = f"| {mouse['mouse']} | {windows:,} | {mouse['cells']} | {mouse['hours']:.1f} | {shares} | {minutes} |"
        assert row in page


def sizes(n_windows):
    """Return the block lengths for a recording of the given length."""
    return [piece.stop - piece.start for piece in demo.cut(n_windows)]


def test_a_short_last_piece_joins_the_one_before():
    """A tail shorter than the vote width is scored with its predecessor."""
    assert sizes(2 * demo.PIECE + demo.VOTE - 1) == [demo.PIECE, demo.PIECE + demo.VOTE - 1]
    assert sizes(2 * demo.PIECE + demo.VOTE) == [demo.PIECE, demo.PIECE, demo.VOTE]

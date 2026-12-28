"""Compare EEG, muscle activity and cell traces for within-mouse sleep scoring.

Run "python demo.py" to read the bundled archives, print the comparison table
and write results.json and sleep.png. They go to results/ unless --output-dir
names another folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import matplotlib
import numpy as np
import scipy

from sleep_states import (
    decode,
    fdr,
    judge_alone,
    kappa,
    learn,
    majority_vote,
    remove_drift,
    shift_test,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
MICE = (1, 2, 3, 4, 5)
STATES = ("wake", "NREM", "REM")
REM = 2
WINDOW = 10  # Seconds per human-scored window.
PIECE = 180  # Half-hour blocks keep neighboring windows together.
N_FOLDS = 5
DRIFT = 361  # An odd width centers the roughly hour-long filter on one window.
VOTE = 5
SHRINK = 0.1
FALSE_DISCOVERY_RATE = 0.05
SIGNALS = {
    "EEG": ("eeg",),
    "EEG with squares": ("eeg", "squares"),
    "cells": ("cells",),
    "EEG + cells": ("eeg", "cells"),
    "EEG with squares + cells": ("eeg", "squares", "cells"),
    "EEG + muscle": ("eeg", "muscle"),
    "all three": ("eeg", "muscle", "cells"),
}
METHODS = ALONE, MAJORITY, MARKOV = "alone", "majority vote", "hidden Markov model"
N_CELLS, N_DRAWS, SEED = (5, 10, 20, 40, 80), 10, 0


def data_file(mouse):
    """Return the archive path for a mouse number without opening the file."""
    return HERE / "data" / f"mouse{mouse}.npz"


def load(mouse):
    """Load window features and reference states for one mouse.

    Parameters
    ----------
    mouse : int
        Mouse number used in the archive filename.

    Returns
    -------
    data : dict of str to ndarray
        Float arrays with n rows of 10-second windows. The columns hold
        four log EEG powers, one log EMG variance or one dF/F per cell.
    human : ndarray of shape (n,)
        Integer codes for wake, NREM and REM, in that order starting at zero.

    Raises
    ------
    FileNotFoundError
        If the archive is missing.
    KeyError
        If a required array is missing.
    """
    with np.load(data_file(mouse)) as file:
        data = {name: file[name].astype(float) for name in ("eeg", "muscle", "cells")}
        return data, file["state"].astype(int)


def cut(n_windows):
    """Split a recording into half-hour blocks for cross-validation.

    Parameters
    ----------
    n_windows : int
        Recording length in 10-second windows.

    Returns
    -------
    list of slice
        Consecutive blocks covering all rows. A tail shorter than the vote
        width joins the previous block if there is one.
    """
    edges = [*range(0, n_windows, PIECE), n_windows]
    if len(edges) > 2 and edges[-1] - edges[-2] < VOTE:
        del edges[-2]
    return [slice(start, stop) for start, stop in pairwise(edges)]


def drift_free_folds(cells):
    """Remove slow drift without letting held-out signals affect training features.

    Parameters
    ----------
    cells : ndarray of shape (n_windows, n_cells)
        Mean dF/F per 10-second window.

    Returns
    -------
    list of ndarray
        One matrix of residual dF/F per fold, each with the input shape.
        Held-out rows use the full recording available for offline scoring.

    Raises
    ------
    ValueError
        If the cell matrix is nonfinite or a filtered interval has fewer
        than two rows, or if the input is not two-dimensional.
    """
    whole = remove_drift(cells, DRIFT)
    folds = []
    for fold in range(N_FOLDS):
        table, start = whole.copy(), 0
        # The sentinel includes the final training stretch after the last held-out block.
        for piece in [*cut(len(cells))[fold::N_FOLDS], slice(len(cells), None)]:
            if start < piece.start:
                table[start : piece.start] = remove_drift(cells[start : piece.start], DRIFT)
            start = piece.stop
        folds.append(table)
    return folds


def squared_folds(eeg):
    """Multiply the EEG columns in pairs so a linear model can fit curved boundaries.

    Parameters
    ----------
    eeg : ndarray of shape (n_windows, n_bands)
        Log band power per 10-second window.

    Returns
    -------
    list of ndarray
        One table per fold with a column for every square and pairwise product.
        Each band is first standardized with that fold's training rows only.
    """
    left, right = np.triu_indices(eeg.shape[1])
    folds = []
    for fold in range(N_FOLDS):
        training = np.ones(len(eeg), dtype=bool)
        for piece in cut(len(eeg))[fold::N_FOLDS]:
            training[piece] = False
        scaled = (eeg - eeg[training].mean(axis=0)) / eeg[training].std(axis=0)
        folds.append(scaled[:, left] * scaled[:, right])
    return folds


def cross_validate(tables, human):
    """Predict each block using a model fitted on the other folds of the same mouse.

    Parameters
    ----------
    tables : sequence of ndarray
        One (n_windows, n_features) table per fold, in fold order. Rows use
        the same time axis and columns use the same units across folds.
    human : ndarray of shape (n_windows,)
        Integer reference states for consecutive 10-second windows.

    Returns
    -------
    dict of str to ndarray
        One integer path of shape (n_windows,) per method, in recording order.

    Raises
    ------
    ValueError
        If the folds are incomplete or misaligned, or a training split or
        held-out block fails the model's feature or state checks.
    """
    human = np.asarray(human)
    if human.ndim != 1 or not human.size:
        raise ValueError("expected a nonempty sequence of reference states")
    if len(tables) != N_FOLDS:
        raise ValueError(f"expected exactly {N_FOLDS} fold tables")
    tables = [np.asarray(table) for table in tables]
    if any(table.ndim != 2 or table.shape[0] != human.size for table in tables):
        raise ValueError("each fold table needs one row per reference state")
    if not tables[0].shape[1] or any(table.shape != tables[0].shape for table in tables):
        raise ValueError("fold tables must have the same nonempty feature columns")
    pieces = cut(len(human))
    if len(pieces) < 2:
        raise ValueError("cross-validation needs at least two blocks")
    found = np.empty((len(METHODS), len(human)), dtype=int)
    for fold, table in enumerate(tables):
        scored = [piece for i, piece in enumerate(pieces) if i % N_FOLDS != fold]
        model = learn(
            [table[piece] for piece in scored], [human[piece] for piece in scored], shrink=SHRINK
        )
        # Reset temporal context at block boundaries for both the vote and the HMM.
        for piece in pieces[fold::N_FOLDS]:
            alone = judge_alone(model, table[piece])
            found[:, piece] = alone, majority_vote(alone, VOTE), decode(model, table[piece])
    return dict(zip(METHODS, found))


def compare(found, human):
    """Measure agreement and REM detection over all held-out windows of one mouse.

    Parameters
    ----------
    found, human : ndarray of shape (n_windows,)
        Predicted and reference state codes, respectively.

    Returns
    -------
    dict
        Accuracy (right), kappa, REM recall (rem_found) and REM precision
        (rem_right). A zero denominator gives None for that REM measure.

    Raises
    ------
    ValueError
        If the sequences cannot be compared or kappa is undefined.
    """
    both = int(((found == REM) & (human == REM)).sum())
    n_human, n_found = int((human == REM).sum()), int((found == REM).sum())
    return {
        "right": float((found == human).mean()),
        "kappa": kappa(found, human),
        "rem_found": both / n_human if n_human else None,
        "rem_right": both / n_found if n_found else None,
    }


def known_facts(data, human):
    """Summarize cell activity and EEG power ratios by reference state.

    Parameters
    ----------
    data : dict of str to ndarray
        Window features from load, before drift removal.
    human : ndarray of shape (n_windows,)
        Reference labels containing all three states.

    Returns
    -------
    dict of str to list
        Mean dF/F, delta power relative to wake and theta-to-delta ratio,
        each in wake, NREM, REM order. Power ratios use geometric means.
    """
    delta, theta = data["eeg"][:, 0], data["eeg"][:, 1]
    states = [human == k for k in range(len(STATES))]
    return {
        "cell_activity": [float(data["cells"][state].mean()) for state in states],
        "delta_power_to_wake": [
            float(np.exp(delta[state].mean() - delta[states[0]].mean())) for state in states
        ],
        "theta_to_delta": [float(np.exp((theta - delta)[state].mean())) for state in states],
    }


def study(mouse):
    """Evaluate every signal combination and test cell activity in one mouse.

    Parameters
    ----------
    mouse : int
        Mouse number used for the archive and the random subset seed.

    Returns
    -------
    summary : dict
        Input hash, recording duration in hours, cell count, state fractions,
        signal summaries, scores, subset results and counts by state.
    found : dict
        Predictions indexed by signal combination and method. Each path
        contains one integer state per 10-second window.

    Raises
    ------
    ValueError
        If the features, reference states or folds fail model or test checks.
    """
    data, human = load(mouse)
    n_windows, n_cells = data["cells"].shape
    folds = [
        data | {"cells": cells, "squares": squares}
        for cells, squares in zip(drift_free_folds(data["cells"]), squared_folds(data["eeg"]))
    ]

    found = {
        name: cross_validate([np.hstack([fold[part] for part in parts]) for fold in folds], human)
        for name, parts in SIGNALS.items()
    }

    # Seeding by mouse makes the draws independent of worker scheduling.
    rng = np.random.default_rng([SEED, mouse])
    by_number = {}
    for number in (n for n in N_CELLS if n < n_cells):
        draws = [rng.choice(n_cells, number, replace=False) for _ in range(N_DRAWS)]
        paths = [
            cross_validate([np.hstack([f["eeg"], f["cells"][:, d]]) for f in folds], human)
            for d in draws
        ]
        by_number[number] = float(np.mean([kappa(path[MARKOV], human) for path in paths]))
    by_number[n_cells] = kappa(found["EEG + cells"][MARKOV], human)

    # These full-recording tests describe cells and never select predictors.
    drift_free = remove_drift(data["cells"], DRIFT)
    tests = [shift_test(drift_free, human == k) for k in range(len(STATES))]
    effect, p = (np.stack(part) for part in zip(*tests))
    clear = fdr(p.ravel()).reshape(p.shape) < FALSE_DISCOVERY_RATE

    summary = {
        "mouse": mouse,
        "data_sha256": hashlib.sha256(data_file(mouse).read_bytes()).hexdigest(),
        "hours": n_windows * WINDOW / 3600,
        "cells": n_cells,
        "share": {name: float((human == k).mean()) for k, name in enumerate(STATES)},
        "known_facts": known_facts(data, human),
        "scores": {
            name: {method: compare(path, human) for method, path in paths.items()}
            for name, paths in found.items()
        },
        "kappa_by_number_of_cells": by_number,
        "cells_more_active_in": {
            name: int((clear[k] & (effect[k] > 0)).sum()) for k, name in enumerate(STATES)
        },
    }
    return summary, found


def average(mice, signal, method, measure):
    """Average a score across mice, giving each recording equal weight.

    Parameters
    ----------
    mice : sequence of dict
        Per-mouse summaries from study.
    signal, method, measure : str
        Successive keys in each summary's scores dictionary.

    Returns
    -------
    float or None
        Mean score in the original units, or None if any value is undefined.
    """
    values = [mouse["scores"][signal][method][measure] for mouse in mice]
    return None if None in values else float(np.mean(values))


def percent(share):
    """Format a fraction as a whole percentage and an undefined value as a dash."""
    return "—" if share is None else f"{share:.0%}"


def results_table(mice):
    """Return the README table as Markdown from a sequence of mouse summaries."""
    lines = [
        "| Signals | Each window alone | Majority vote | Hidden Markov model | REM recall | REM precision |",
        "|---|---|---|---|---|---|",
    ]
    for signal in SIGNALS:
        scores = [f"{average(mice, signal, method, 'kappa'):.2f}" for method in METHODS]
        rem = [percent(average(mice, signal, MARKOV, m)) for m in ("rem_found", "rem_right")]
        lines.append(f"| {' | '.join([signal, *scores, *rem])} |")
    return "\n".join(lines)


def bouts(inside):
    """Return (start, length) in windows for each True run in a Boolean sequence."""
    edges = np.flatnonzero(np.diff([False, *inside, False]))
    return list(zip(edges[::2], edges[1::2] - edges[::2]))


def draw(mice, example, output):
    """Save the example time course and across-mouse comparisons.

    Parameters
    ----------
    mice : sequence of dict
        Summaries from study, in mouse order.
    example : tuple
        Mouse 1 features, reference labels and predictions with at least
        four hours of aligned 10-second windows.
    output : Path
        Destination for the figure.

    Returns
    -------
    None
        Writes the figure to output.
    """
    data, human, found = example
    colors = {"EEG": "#888888", "cells": "#56b4e9", "EEG + cells": "#d55e00"}
    colors |= {"EEG + muscle": "#009e73", "all three": "#333333"}
    width = 4 * 3600 // WINDOW
    # Use only human scores to select the example, so model performance cannot influence it.
    rem = np.convolve(human == REM, np.ones(width), mode="valid")
    part = slice(int(rem.argmax()), int(rem.argmax()) + width)
    hours = np.arange(width + 1) * WINDOW / 3600

    figure = plt.figure(figsize=(11, 8.5), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=(1.25, 1))
    top.suptitle("Mouse 1: the four hours with the most REM sleep")
    bottom.suptitle("All five mice")
    rows = top.subplots(4, 1, sharex=True, height_ratios=(1, 1, 1, 1.6))
    paths = {
        "Human scoring": (human, "black"),
        "EEG only": (found["EEG"][MARKOV], colors["EEG"]),
        "EEG + cells": (found["EEG + cells"][MARKOV], colors["EEG + cells"]),
    }
    for axis, (name, (path, color)) in zip(rows, paths.items()):
        axis.stairs(-path[part], hours, baseline=None, color=color, linewidth=1)
        shaded = [(hours[first], n * WINDOW / 3600) for first, n in bouts(path[part] == REM)]
        axis.broken_barh(shaded, (-2.3, 2.6), color=color, alpha=0.25, linewidth=0)
        axis.set(yticks=(0, -1, -2), yticklabels=STATES, ylim=(-2.3, 0.3))
        axis.set_title(name, loc="left", fontsize=10)
    cells = remove_drift(data["cells"], DRIFT)
    cells = cells / cells.std(axis=0)
    # Reference labels determine only the display order of the cells.
    order = np.argsort(cells[human == REM].mean(axis=0) - cells[human != REM].mean(axis=0))
    rows[3].imshow(
        cells[part][:, order].T,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-3,
        vmax=3,
        extent=(0, 4, 0, len(order)),
        interpolation="nearest",
    )
    rows[3].set(ylabel="cells", xlabel="time (hours)")
    rows[3].set_title(
        "Activity of each cell (red: high), sorted by the change in REM", loc="left", fontsize=10
    )

    kappas, rems, numbers = bottom.subplots(1, 3, width_ratios=(1.3, 1, 1))
    for i, (signal, color) in enumerate(colors.items()):
        alone, memory = (
            [mouse["scores"][signal][method]["kappa"] for mouse in mice]
            for method in (ALONE, MARKOV)
        )
        for start, end in zip(alone, memory):
            kappas.plot((i - 0.18, i + 0.18), (start, end), color=color, alpha=0.4, linewidth=1)
        kappas.plot([i - 0.18] * len(mice), alone, "o", color=color, markerfacecolor="white")
        kappas.plot([i + 0.18] * len(mice), memory, "o", color=color)
        kappas.hlines(np.mean(memory), i, i + 0.36, color=color, linewidth=2)
        rems.plot(
            [mouse["scores"][signal][MARKOV]["rem_found"] for mouse in mice],
            [mouse["scores"][signal][MARKOV]["rem_right"] for mouse in mice],
            "o",
            color=color,
            label=signal,
        )
    kappas.set_xticks(range(len(colors)), colors, rotation=20)
    kappas.set(ylabel="agreement with human scoring (kappa)")
    kappas.set_title("Open: each window alone. Filled: Markov model", fontsize=10)
    rems.set(xlabel="REM recall (share of REM found)", ylabel="REM precision (share confirmed)")
    rems.set(xlim=(0, 1), ylim=(0, 1))
    rems.set_title("REM sleep, one dot per mouse", fontsize=10)
    rems.legend(fontsize=8, loc="lower left")
    for mouse in mice:
        curve = {0: mouse["scores"]["EEG"][MARKOV]["kappa"]} | mouse["kappa_by_number_of_cells"]
        numbers.plot(
            list(curve), list(curve.values()), "o-", markersize=4, label=f"mouse {mouse['mouse']}"
        )
    numbers.set(xlabel="number of cells added to the EEG", ylabel="kappa")
    numbers.set_title("Agreement by number of cells", fontsize=10)
    numbers.legend(fontsize=8)
    for axis in (*rows[:3], kappas, rems, numbers):
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main(argv=None):
    """Analyze mice, save the results and print the Markdown table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=HERE / "results",
        help="directory for results.json and sleep.png (default: results/ next to demo.py)",
    )
    output = parser.parse_args(argv).output_dir
    output.mkdir(parents=True, exist_ok=True)

    # One process per mouse, but never more than the machine has cores.
    with ProcessPoolExecutor(max_workers=min(len(MICE), os.cpu_count() or 1)) as pool:
        mice, found = zip(*pool.map(study, MICE))
    table = results_table(mice)
    results = {
        "settings": {
            "window_seconds": WINDOW,
            "piece_windows": PIECE,
            "folds": N_FOLDS,
            "drift_windows": DRIFT,
            "vote_windows": VOTE,
            "shrink": SHRINK,
            "false_discovery_rate": FALSE_DISCOVERY_RATE,
            "cell_draws": N_DRAWS,
            "seed": SEED,
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "mice": mice,
    }
    (output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    draw(mice, (*load(MICE[0]), found[0]), output / "sleep.png")
    print(table)


if __name__ == "__main__":
    main()

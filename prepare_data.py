"""Rebuild the bundled archives from the first part of each published recording.

The demo reads the archives directly. Rebuilding requires h5py and the label,
calcium trace and filtered electrical files from https://doi.org/10.12751/g-node.1762hn
under each mouse's part1 directory.

    python prepare_data.py "path/to/Processed data"
"""

import io
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader

from sleep_states import band_power

MICE = ("#1", "#2", "#3", "#4_1", "#5")
WINDOW, EEG_RATE = 10, 1000  # Match the scoring interval (s) and electrical rate (Hz).
STATE = {"W": 0, "MA": 0, "NR": 1, "R": 2}  # Brief awakenings count as wake.


def read_table(path):
    """Read the MATLAB label table embedded in the function workspace.

    Parameters
    ----------
    path : path-like
        Behavior recording label file for one recording part.

    Returns
    -------
    dict of str to ndarray
        Flattened columns, including one timestamp and sleep label per frame.

    Raises
    ------
    KeyError
        If the function workspace is missing from the loaded file.
    ValueError
        If a structured array lacks the expected metadata field.
    """
    # This table layout requires a private SciPy reader and fixed metadata positions.
    hidden = loadmat(path)["__function_workspace__"].tobytes()
    reader = MatFile5Reader(io.BytesIO(hidden), byte_order="<", struct_as_record=True)
    reader.mat_stream.seek(8)
    reader.initialize_read()
    header, _ = reader.read_var_header()
    parts = reader.read_var_array(header, False)["MCOS"][0, 0]
    if parts.dtype.names:
        parts = parts["_ObjectMetadata"]
    while parts.size == 1:
        parts = parts.ravel()[0]
    parts = parts.ravel()
    columns, names = parts[2].ravel(), parts[7].ravel()
    return {str(name.ravel()[0]): column.ravel() for name, column in zip(names, columns)}


def read_eeg(path):
    """Read filtered electrical signals and their start time in either MATLAB format.

    Parameters
    ----------
    path : path-like
        Filtered EEG and EMG file for one recording part.

    Returns
    -------
    eeg : ndarray of shape (n_eeg,)
        EEG channel 2 in source units at 1,000 samples per second.
    emg : ndarray of shape (n_emg,)
        Neck EMG in source units at the same rate.
    start : datetime
        Electrical start time with whole-second resolution.

    Raises
    ------
    ValueError
        If the stored start time does not match the expected timestamp format.

    Notes
    -----
    Channel 1 is nearly flat in mouse 2, so every mouse uses channel 2.
    """
    if h5py.is_hdf5(path):
        with h5py.File(path) as file:
            data = file["filteredEEG"]
            start = "".join(chr(letter) for letter in data["starttime"][()].ravel())
            eeg, emg = data["EEG2"][()].ravel(), data["EMG"][()].ravel()
    else:
        data = loadmat(path, variable_names=["filteredEEG"])["filteredEEG"][0, 0]
        start = str(data["starttime"].ravel()[0])
        eeg, emg = data["EEG2"].ravel(), data["EMG"].ravel()
    return eeg, emg, datetime.strptime(start, "%Y-%m-%d %H:%M:%S")


def prepare(folder):
    """Align one recording part and reduce it to complete 10-second windows.

    Parameters
    ----------
    folder : pathlib.Path
        Directory containing the three processed MATLAB files for one part.

    Returns
    -------
    dict of str to ndarray
        For n windows and c cells, eeg (n, 4) holds natural log band powers,
        muscle (n, 1) holds natural log EMG variance and cells (n, c) holds
        mean dF/F. State codes in state (n,) are wake 0, NREM 1 and REM 2.

    Raises
    ------
    ValueError
        For malformed timestamps, a negative sample offset, unequal electrical
        lengths, decreasing image times, a frame count mismatch, a window
        without frames, invalid EEG power or nonpositive EMG variance.
    KeyError
        If a required field is missing or a sleep label is unknown.
    """
    labels = read_table(folder / "Behavior recording_Label.mat")
    clock = [datetime.strptime(str(t[0]), "%Y-%m-%d %H:%M:%S.%f") for t in labels["realtime"]]
    time = np.array([(t - clock[0]).total_seconds() for t in clock])
    stage = np.array([STATE[str(s[0])] for s in labels["sleep_stage"]])
    dff = loadmat(folder / "Calcium imaging_Trace.mat", variable_names=["dff"])["dff"]

    # Use the first image as the origin so both signals share window boundaries.
    eeg, emg, start = read_eeg(folder / "EEGEMG recording_Filtered.mat")
    early = round((clock[0] - start).total_seconds() * EEG_RATE)
    if early < 0 or eeg.size != emg.size or (np.diff(time) < 0).any():
        raise ValueError("the clocks or the lengths of the EEG and the imaging do not fit")
    if dff.shape[1] != time.size:
        raise ValueError("expected one time for each image")
    eeg, emg = eeg[early:], emg[early:].astype(float)

    size = WINDOW * EEG_RATE
    # Stop at the shorter coverage to avoid a partially observed final window.
    n = min(int(time[-1] // WINDOW), eeg.size // size)
    window = (time // WINDOW).astype(int)
    inside = window < n
    frames = np.bincount(window[inside], minlength=n)
    if (frames == 0).any():
        raise ValueError("a window without images has no cells and no state")
    cells = np.stack([np.bincount(window[inside], trace[inside], n) for trace in dff], axis=1)
    # A new window boundary can split the original scores. Ties favor the lowest code.
    votes = np.zeros((n, 3), dtype=int)
    np.add.at(votes, (window[inside], stage[inside]), 1)
    muscle = emg[: n * size].reshape(n, size).var(axis=1)
    if not (muscle > 0).all():
        raise ValueError("the muscle signal is flat for a whole window")
    print(f"  EEG started {early / EEG_RATE:.1f} s early, {n} windows, {len(dff)} cells")
    return {
        "eeg": band_power(eeg[: n * size], EEG_RATE, WINDOW).astype(np.float32),
        "muscle": np.log(muscle).astype(np.float32)[:, None],
        "cells": (cells / frames[:, None]).astype(np.float32),
        "state": votes.argmax(axis=1).astype(np.uint8),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python prepare_data.py FOLDER_WITH_THE_RECORDINGS")
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    for number, mouse in enumerate(MICE, 1):
        print("Mouse", number)
        data = prepare(Path(sys.argv[1]) / mouse / "part1")
        np.savez_compressed(out / f"mouse{number}.npz", **data)

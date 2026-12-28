# Data for the sleep scoring demo

[`mouse1.npz`](mouse1.npz), [`mouse2.npz`](mouse2.npz), [`mouse3.npz`](mouse3.npz),
[`mouse4.npz`](mouse4.npz) and [`mouse5.npz`](mouse5.npz) are compressed NumPy archives.
Each row represents the same 10-second interval in all four arrays, starting at the
first image. Rows are in time order. The [recording table](../docs/experiment.md#recordings-used-here)
gives the number of windows `N` and cells `C` for each file.

| Array | Shape | Type | Unit | Meaning |
|---|---|---|---|---|
| `eeg` | `(N, 4)` | `float32` | Natural log of power in arbitrary units | EEG channel 2, one column per band in the order below |
| `muscle` | `(N, 1)` | `float32` | Natural log of variance in squared source units | Neck EMG variance within the window, using the full sample count as divisor |
| `cells` | `(N, C)` | `float32` | dF/F, dimensionless | Mean relative fluorescence across frames for each cell, before drift removal |
| `state` | `(N,)` | `uint8` | Categorical code | Human-checked state, 0 for wake, 1 for NREM and 2 for REM |

EEG columns are delta (1–4 Hz), theta (5–9 Hz), sigma (9–15 Hz) and beta (15–30 Hz).
Each band includes its lower edge and excludes its upper edge. Power is the mean
squared Fourier magnitude across bins in that band, without spectral density calibration.
Cell columns identify cells only within a file. The archives contain no raw waveforms,
images, video or absolute timestamps.

## Source and changes

The [published dataset](https://doi.org/10.12751/g-node.1762hn) accompanies the
[2025 data paper](https://doi.org/10.1038/s41597-025-05527-2) in *Scientific Data* 12:1226.
The source and these derived data use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit: Han J and others (2025).

[`prepare_data.py`](../prepare_data.py) uses `part1` from `#1`, `#2`, `#3`, `#4_1` and `#5`
in that order. It [aligns the clocks](../docs/method.md#align-the-recordings), trims
incomplete intervals and reduces the filtered electrical signals and cell traces to
window features. It uses EEG channel 2 throughout because channel 1 is nearly flat
in mouse 2.

The script maps `W` and `MA` (micro-arousals, awakenings shorter than 20 seconds) to wake, `NR` to NREM and `R` to REM
before counting frame labels. The most frequent code wins. Ties favor the lowest code.
The demo reads the archives directly. Rebuilding them from the processed MATLAB files
also requires `h5py`, which is separate from the demo requirements.

# Scoring sleep within each recording

The analysis combines linear discriminant analysis (LDA) with a hidden Markov model (HMM).
It follows the general approach of Somnotate, the 2024 sleep scoring method in the [references](#references),
in a simpler form that also accepts cell traces. The methods are established.
The comparison changes the signals available to the model and how it uses time.

```mermaid
flowchart TD
    A[EEG and EMG samples] --> C[Aligned 10-second windows]
    B[Cell traces and image timestamps] --> C
    C --> D[Half-hour blocks within one mouse]
    D --> E[Fit on training blocks with human scores]
    D --> F[Score held-out blocks]
    E --> F
    F --> G[Compare predictions with human scores]
```

## Align the recordings

[`prepare_data.py`](../prepare_data.py) runs separately from the demo. Its outputs are included.

1. `read_table` reads the timestamp and sleep label for each image. `read_eeg` reads EEG channel 2, EMG and the electrical start time from either MATLAB file format.
2. `prepare` sets time zero to the first image. It rounds the start-time difference to the nearest electrical sample and trims that many samples from the start of both electrical signals.
3. It assigns each frame by elapsed time, so a frame exactly on a boundary starts the next window. Only complete windows up to the earlier of the last image timestamp and the end of the electrical signals are kept.
4. The most frequent mapped frame label supplies the reference state. This handles windows that straddle a change in the original scoring. The [array guide](../data/README.md) gives the label codes and tie rule.

The script rejects a negative sample offset, unequal electrical lengths, decreasing image
times, mismatched frame counts and retained windows without images. Start alignment
does not estimate how the two clocks might drift apart later.

## Build the features

- **EEG.** [`band_power`](../sleep_states/signals.py) subtracts the window mean and applies a Hann taper to reduce spectral leakage. It averages squared Fourier magnitudes within each band and takes the natural log. The upper edge is excluded so adjacent bands do not share a bin.
- **EEG with squares.** `squared_folds` adds the square of each band power and the product of each pair, ten columns in all. LDA draws straight boundaries between states, and these columns let them curve. Each band is standardized first with the mean and spread of the training rows of its fold.
- **EMG.** `prepare` takes the natural log of the within-window variance. This gives one measure of muscle activity regardless of signal polarity.
- **Cells.** `prepare` averages dF/F across frames for each cell. `remove_drift` subtracts each cell's centered running median over 361 windows, about one hour. Repeating the nearest value at each edge keeps the filter within the supplied interval. At the two ends of a training stretch the first and last window therefore become exactly zero, and rows within half an hour of an end are filtered with fewer real neighbors than held-out rows. This costs the cells a little and does not favor them.

## Hold out blocks before fitting

[`study`](../demo.py) analyzes each mouse separately. `cut` splits the recording into
180-window blocks. A final block shorter than five windows joins its predecessor.
`cross_validate` assigns successive blocks to five folds in rotation. This distributes
test blocks across the recording while keeping adjacent windows together within a block.

For each fold, the other four folds supply the training features and labels.
`drift_free_folds` filters every uninterrupted stretch of training data separately.
Otherwise a centered median near a boundary could pass a held-out signal into training.
For the held-out rows it uses the median from the whole recording. At scoring time,
the surrounding signals are available and the held-out labels are reserved for evaluation.

All mice use the same settings. Every signal combination uses the same splits and
the same three scoring rules. EEG plus muscle provides a comparison using the signals
available to the human scorers. Cells alone show how much can be recovered without EEG.
There is no muscle-only model.

## Fit one model and compare three scoring rules

[`learn`](../sleep_states/model.py) standardizes columns using training means and
standard deviations. LDA models each state's signals with a different Gaussian mean
and a shared covariance. With many cells, estimating that covariance can be unstable.
The fit gives 90% weight to the pooled covariance and 10% to a scaled identity matrix
with the same trace.

The model stores the fraction of training windows in each state. It counts transitions
only within blocks to avoid inventing transitions across gaps. One extra count per
possible transition keeps an unobserved transition possible during decoding.

| Rule | How it scores a held-out block | What it tests |
|---|---|---|
| `judge_alone` | Adds log state frequencies to the LDA log likelihoods and picks the largest score per window. | Evidence from one feature row |
| `majority_vote` | Takes the most frequent independent prediction in a centered five-window neighborhood. Only available windows vote at the edges. Ties favor the lowest code. | Local smoothing |
| `decode` | Starts with state frequencies and uses the Viterbi algorithm to maximize the joint score from emissions and transitions over the block. | Learned persistence and transition patterns |

All three start fresh at each block. The HMM can favor a sustained state through a
brief ambiguous interval. It can also change an earlier prediction using later evidence.

## Measure performance

`compare` evaluates the assembled held-out predictions once per mouse. Accuracy is
the fraction of correct windows. [`kappa`](../sleep_states/stats.py) subtracts the agreement
expected from the two sets of state frequencies and divides by the remaining possible
agreement. The [main table](../README.md) defines REM recall and precision.

`average` weights each mouse equally. An undefined REM fraction stays undefined
if any mouse lacks the relevant denominator. `results_table` prints a dash for it.
`main` saves settings, software versions, input hashes and per-mouse results in
[JSON](../results/results.json). `draw` generates the [figure](../results/sleep.png). `make docker-demo` writes fresh copies of both to `artifacts/docker/`.

### How many cells contribute?

`study` repeats the EEG comparison with random subsets of 5, 10, 20, 40 and 80 cells
when the subset is smaller than the population. For each size it draws 10 subsets.
No cell occurs twice within a subset. The seed combines 0 with the mouse number.
Each subset stays fixed across folds. The reported score is mean HMM kappa across draws.

### Which cells are more active in each state?

This separate analysis uses the full recording after drift removal. Neighboring windows
are correlated, so treating every window as independent would overstate the evidence.
`shift_test` compares each cell's mean inside a state with its mean outside it.
It rotates the state mask through every circular offset, preserving runs of sleep.
An FFT computes all sums at once. The two-sided p-value is the fraction of offsets,
including zero, with an absolute difference at least as large as the observed one.

`fdr` applies the Benjamini–Hochberg correction jointly to all cells and all three states
within one mouse. `study` counts positive differences with adjusted p-values below 0.05.
These tests play no role in choosing features for prediction. See [assumptions](results.md#limitations).

## Lessons for rare events in long EEG recordings

REM occupies a small share of windows. In mouse 1 the EEG majority vote achieved
88.8% accuracy without calling any REM. Report both recall and precision,
and specify whether the unit is a window or an event. This analysis measures windows.
Comparing the three rules on identical blocks isolates the effect of using temporal order.
Channel quality and clock alignment matter before fitting any model, as the weak EEG
channel and separate imaging clock illustrate here.

## What the tests check

- [Signals](../tests/test_signals.py) use sinusoids, amplitude scaling and a burst on a slow trend to check feature extraction.
- [Models](../tests/test_model.py) compare LDA with Gaussian densities and Viterbi with exhaustive search. Simulated recordings test persistent and independent states.
- [Statistics](../tests/test_stats.py) check worked examples, explicit circular shifts and simulated signals with and without an association.
- [Demo](../tests/test_demo.py) changes held-out labels and signals separately to check isolation. It rejects missing or misaligned fold inputs and checks short blocks and metrics. It reruns the whole analysis, compares it with the saved results, and checks the numbers in the README and the tables in the docs against them.

After installation the demo and the tests each take under a minute.

## References

- Aime M and others. Paradoxical somatodendritic decoupling supports cortical plasticity during REM sleep. *Science* 376:724–730 (2022). [doi:10.1126/science.abk2734](https://doi.org/10.1126/science.abk2734)
- Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *J. R. Stat. Soc. B* 57:289–300 (1995). [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
- Brodersen PJN and others. Somnotate: A probabilistic sleep stage classifier for studying vigilance state transitions. *PLOS Comput. Biol.* 20:e1011793 (2024). [doi:10.1371/journal.pcbi.1011793](https://doi.org/10.1371/journal.pcbi.1011793)
- Han J and others. 24-hour simultaneous mPFC's miniature 2-photon imaging, EEG-EMG, and video recording during natural behaviors. *Sci. Data* 12:1226 (2025). [doi:10.1038/s41597-025-05527-2](https://doi.org/10.1038/s41597-025-05527-2). [doi:10.12751/g-node.1762hn](https://doi.org/10.12751/g-node.1762hn)
- Harris KD. Nonsense correlations in neuroscience. *bioRxiv* (2020). [doi:10.1101/2020.11.29.402719](https://doi.org/10.1101/2020.11.29.402719)
- Hong J and others. Prefrontal cortical regulation of REM sleep. *Nat. Neurosci.* 26:1820–1832 (2023). [doi:10.1038/s41593-023-01398-1](https://doi.org/10.1038/s41593-023-01398-1)
- Rabiner LR. A tutorial on hidden Markov models and selected applications in speech recognition. *Proc. IEEE* 77:257–286 (1989). [doi:10.1109/5.18626](https://doi.org/10.1109/5.18626)

# What changed when cells were added to EEG?

The clearest change was in REM precision. With the hidden Markov model (HMM), the mean
rose from 49% to 76%. Mean kappa across wake, NREM and REM rose from 0.81 to 0.87.
Accuracy rose from 89% to 93%. Always choosing each mouse's most common state
would give 53% mean accuracy.

Mean REM recall also rose, from 44% to 66%. That gain does not require cells.
EEG with squares, a [stronger EEG model](method.md#build-the-features), reached 66% without them.
Adding cells to that model raised precision from 50% to 77%, kappa from 0.83 to 0.88
and recall from 66% to 68%.

Each mouse contributes equally. All comparisons use the unrounded
[per-mouse scores](../results/results.json). The [summary table](../README.md)
rounds kappa to two decimals and percentages to whole numbers.

## How to read the figure

[Open the figure](../results/sleep.png) alongside these comparisons. It leaves out the two
combinations with squares, which appear in the tables only.

- **Top three rows.** The four hours with the most human-scored REM in mouse 1 contain 36 minutes of REM. Each row shades its own REM windows. Compare the gray EEG and orange EEG-plus-cells predictions with the black human scores above them.
- **Heat map.** Each row is a cell. After drift removal, activity is divided by that cell's standard deviation. Red indicates high activity and blue low activity. Many cells brighten together during REM.
- **Bottom left.** Lines pair each mouse's independent score (open circle) and HMM score (filled circle). Short horizontal bars show mean HMM kappa.
- **Bottom center.** Each dot represents one mouse and signal combination. Rightward means greater REM recall and upward means greater precision.
- **Bottom right.** Each line represents one mouse. The first point uses EEG alone and the last uses all available cells with EEG. Colors here identify mice.

The example favors REM by design. The heat map sorts cells by their mean activity
difference between human-scored REM and all other windows across the full recording.
That ordering is for display only. The scores below cover the entire retained recording.

## Scores by mouse

The three kappa columns compare independent windows, the five-window majority vote
and the HMM. Accuracy and both REM measures use the HMM.

| Mouse | Signals | Alone | Vote | HMM | Accuracy | REM recall | REM precision |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | EEG | 0.792 | 0.790 | 0.846 | 91.5% | 44.5% | 54.2% |
| 1 | EEG with squares | 0.799 | 0.800 | 0.861 | 92.1% | 65.3% | 55.3% |
| 1 | cells | 0.711 | 0.771 | 0.816 | 89.8% | 65.7% | 83.5% |
| 1 | EEG + cells | 0.873 | 0.870 | 0.894 | 94.2% | 68.3% | 85.7% |
| 1 | EEG with squares + cells | 0.878 | 0.873 | 0.897 | 94.3% | 69.3% | 85.9% |
| 1 | EEG + muscle | 0.831 | 0.818 | 0.851 | 91.5% | 73.2% | 53.9% |
| 1 | all three | 0.876 | 0.866 | 0.885 | 93.6% | 68.0% | 83.8% |
| 2 | EEG | 0.636 | 0.698 | 0.757 | 85.9% | 35.9% | 52.8% |
| 2 | EEG with squares | 0.633 | 0.702 | 0.798 | 88.1% | 60.7% | 59.7% |
| 2 | cells | 0.372 | 0.410 | 0.572 | 75.2% | 46.6% | 48.9% |
| 2 | EEG + cells | 0.662 | 0.717 | 0.783 | 87.2% | 56.0% | 56.7% |
| 2 | EEG with squares + cells | 0.672 | 0.731 | 0.804 | 88.5% | 62.0% | 61.5% |
| 2 | EEG + muscle | 0.845 | 0.844 | 0.861 | 91.8% | 69.9% | 70.2% |
| 2 | all three | 0.862 | 0.852 | 0.878 | 92.8% | 71.2% | 74.9% |
| 3 | EEG | 0.813 | 0.833 | 0.855 | 92.8% | 20.9% | 48.9% |
| 3 | EEG with squares | 0.808 | 0.828 | 0.821 | 90.3% | 71.6% | 35.0% |
| 3 | cells | 0.638 | 0.761 | 0.840 | 91.6% | 74.4% | 76.9% |
| 3 | EEG + cells | 0.880 | 0.909 | 0.922 | 96.0% | 76.7% | 81.7% |
| 3 | EEG with squares + cells | 0.878 | 0.908 | 0.915 | 95.7% | 76.3% | 75.2% |
| 3 | EEG + muscle | 0.907 | 0.919 | 0.884 | 93.8% | 86.5% | 53.3% |
| 3 | all three | 0.920 | 0.922 | 0.936 | 96.7% | 79.5% | 89.5% |
| 4 | EEG | 0.726 | 0.782 | 0.784 | 87.1% | 72.5% | 40.9% |
| 4 | EEG with squares | 0.725 | 0.789 | 0.815 | 89.3% | 63.2% | 48.8% |
| 4 | cells | 0.569 | 0.653 | 0.718 | 84.0% | 62.9% | 78.0% |
| 4 | EEG + cells | 0.788 | 0.841 | 0.870 | 92.6% | 66.3% | 77.9% |
| 4 | EEG with squares + cells | 0.800 | 0.850 | 0.875 | 93.0% | 68.0% | 80.9% |
| 4 | EEG + muscle | 0.864 | 0.879 | 0.875 | 92.8% | 78.7% | 60.6% |
| 4 | all three | 0.854 | 0.877 | 0.889 | 93.7% | 68.8% | 76.1% |
| 5 | EEG | 0.761 | 0.793 | 0.826 | 90.2% | 45.4% | 49.3% |
| 5 | EEG with squares | 0.754 | 0.782 | 0.843 | 90.9% | 67.0% | 53.1% |
| 5 | cells | 0.660 | 0.751 | 0.832 | 90.6% | 48.6% | 81.4% |
| 5 | EEG + cells | 0.829 | 0.852 | 0.897 | 94.2% | 61.2% | 78.2% |
| 5 | EEG with squares + cells | 0.826 | 0.850 | 0.903 | 94.6% | 65.1% | 79.6% |
| 5 | EEG + muscle | 0.876 | 0.873 | 0.878 | 92.9% | 81.5% | 59.5% |
| 5 | all three | 0.891 | 0.886 | 0.914 | 95.1% | 71.8% | 79.1% |

### Where the comparisons differ

- **EEG plus cells.** Kappa and REM precision improved in every mouse relative to EEG alone. Recall improved in four. In mouse 4 it fell from 72.5% to 66.3% while precision rose from 40.9% to 77.9%.
- **EEG with squares.** Recall rose in four mice compared with plain EEG, most of all in mouse 3 (20.9% to 71.6%), where precision fell from 48.9% to 35.0%. Adding cells to this model improved kappa and precision in every mouse and recall in four. In mouse 5 recall fell from 67.0% to 65.1%.
- **EEG plus muscle.** Mean kappa also rounded to 0.87. Compared with adding cells, adding muscle recovered more REM (78% recall) but a smaller share of calls agreed with the scorers (59% precision).
- **All three.** Mean kappa was highest at 0.90. This combination beat EEG plus muscle in every mouse and led overall in four. EEG with squares plus cells led in mouse 1.
- **Using time.** With EEG plus cells the HMM beat both other rules in all five mice. With EEG plus muscle, mean kappa changed little (0.864 alone, 0.867 with voting and 0.870 with the HMM).

## How much did the cell count matter?

Each entry is HMM kappa with EEG and the indicated number of cells.
[Random subsets](method.md#how-many-cells-contribute) are averaged over repeated draws.
Mouse 2 had only 60 cells, so there is no 80-cell result for that mouse.

| Mouse | EEG only | 5 | 10 | 20 | 40 | 80 | All cells |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.846 | 0.861 | 0.860 | 0.872 | 0.882 | 0.891 | 0.894 |
| 2 | 0.757 | 0.767 | 0.757 | 0.770 | 0.767 | — | 0.783 |
| 3 | 0.855 | 0.860 | 0.859 | 0.879 | 0.899 | 0.920 | 0.922 |
| 4 | 0.784 | 0.809 | 0.818 | 0.846 | 0.844 | 0.855 | 0.870 |
| 5 | 0.826 | 0.863 | 0.867 | 0.883 | 0.889 | 0.894 | 0.897 |

The mean gain grew with cell count, though individual curves sometimes dipped.
Relative to the mean gain from all cells over EEG alone, 5 or 10 random cells
recovered about a third (31% each) and 20 recovered more than half (61%).

## Do the recordings show the expected state differences?

Delta power (1–4 Hz) was 3.4 to 6.3 times as high in NREM as in wake, using
geometric means. Mean cell activity was highest in REM, intermediate in wake
and lowest in NREM in every mouse. The [2023 study](method.md#references) reported that
most prefrontal cells projecting to the lateral hypothalamus were most active in REM.
The theta-to-delta ratio was lowest in NREM in every mouse, but it was higher in REM
than in wake in only two.

The delta column gives the NREM-to-wake ratio. Each triple lists wake, NREM and REM
in that order. Theta-to-delta ratios use geometric means. Cell means use dF/F before
the project's drift removal. The last column counts cells after drift removal and
the [circular shift test and multiple-testing correction](method.md#which-cells-are-more-active-in-each-state).

| Mouse | Delta ratio | Theta/delta | Mean dF/F | Cells more active |
|---|---:|---|---|---|
| 1 | 5.40 | 1.61 / 0.55 / 1.26 | 0.276 / 0.261 / 0.391 | 64 / 11 / 84 |
| 2 | 3.39 | 1.61 / 0.75 / 1.55 | 0.356 / 0.345 / 0.379 | 21 / 6 / 27 |
| 3 | 6.32 | 1.65 / 0.44 / 1.65 | 0.265 / 0.203 / 0.276 | 38 / 2 / 45 |
| 4 | 3.57 | 1.83 / 0.85 / 2.58 | 0.494 / 0.447 / 0.515 | 56 / 17 / 57 |
| 5 | 5.51 | 2.75 / 0.89 / 1.78 | 0.330 / 0.304 / 0.378 | 46 / 12 / 65 |

Of 526 cells, 278 were more active in REM than outside REM, 225 in wake and 48 in NREM.
A cell can count toward two states because each comparison uses a different complement.
The target false discovery rate was 5% across all cell and state tests within each mouse.

## Limitations

- **Sample size.** There are five mice. The size of the improvement varied across animals. The cells and windows are repeated measurements within animals.
- **Method selection.** The method changed once after seeing results. The first version looked for states without human labels, trained on the first half and tested on the second. It missed REM in four mice. One reason was the scarcity of REM in training. The first half of mouse 3 contains only 18 REM windows (3 minutes). The combinations with squares were added last, as a harder comparison for the cells. The current method has yet to be tested on new recordings.
- **Within-mouse fitting.** The cells differ between mice. Each mouse needs a separate model and hours of human scoring. Each held-out half hour lies between training half hours of the same recording. The scores show how well the model fills gaps in a recording that is already partly scored. They do not show how well it scores the hours after the training data.
- **Offline scoring.** The centered drift filter, majority vote and HMM can use later observations. These results describe scoring after the recording ends.
- **Reference labels.** Human scores can be wrong. The scorers used EEG and EMG and did not use the cell traces. That gives EEG plus muscle an advantage when agreement with those scores is the outcome.
- **EEG features.** Both EEG models see four band powers from one channel per window. REM is usually recognized by strong theta and weak delta. Here the theta-to-delta ratio in REM was above its wake value in only two of five mice, and clearly in one (see the table above). Scored window by window, plain EEG found under 4% of REM in every mouse. The EEG scores therefore describe this simple feature set and the model’s use of order. More channels or finer spectra may leave less for the cells to add.
- **Optical signals.** Surrounding light can remain after subtraction. The [2022 study](method.md#references) reported lower cell body activity but higher dendritic activity in REM in this region. Image motion left after correction could let the traces act partly as a movement signal. Cells still raised kappa and REM precision in every mouse when muscle activity was already in the model. See also [recording quality](experiment.md#recording-quality).
- **Circular shifts.** Under the null hypothesis, all offsets must be equally plausible. Slow drift can violate that assumption. Removing it reduces this risk but cannot establish that the assumption holds. In the simulations of the [2020 paper](method.md#references), circular shifting and detrending were each among the methods that could still give many false positives for slowly changing signals, and methods that compare across sessions did best.

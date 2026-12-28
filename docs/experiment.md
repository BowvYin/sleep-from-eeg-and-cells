# Recording sleep and single-cell activity in freely moving mice

The [data paper](https://doi.org/10.1038/s41597-025-05527-2) describes simultaneous
calcium imaging, EEG, EMG and video. The question here is whether activity from one
small field of prefrontal cortex helps distinguish states scored from EEG and EMG.
The EEG electrodes and the microscope sample different parts of the brain.

## What the scorers saw

| State | Parietal EEG | Neck EMG |
|---|---|---|
| Wake | Often low amplitude, with theta during exploration | Variable, with bursts during movement |
| Non-rapid eye movement (NREM) sleep | Large slow waves, prominent delta activity | Low |
| Rapid eye movement (REM) sleep | Low amplitude, with theta activity | Almost silent |

The EEG can look similar in active wake and REM. Neck muscle tone helps separate them.
SleepSign assigned an initial state to each 10-second window. Two people then checked
the scores by hand using EEG and EMG. The published labels mark
micro-arousals (awakenings shorter than 20 seconds) separately.
[Data preparation](../data/README.md) counts them as wake.

## What the microscope measured

The lens targeted the prelimbic area (PrL) of the medial prefrontal cortex (mPFC).
Brain slices confirmed its location. The paper specifies neither a cortical layer
nor a particular cell type. [Earlier studies](method.md#references) examined REM sleep in this region.
One reported that most prefrontal cells projecting to the lateral hypothalamus are most
active in REM sleep. Another found that cell bodies
and nearby dendrites can behave differently in REM. The [results](results.md) compare
these observations with the cell traces used here.

GCaMP6f is a protein that fluoresces more brightly as calcium rises in an active cell.
A miniature two-photon microscope excites the protein with focused light and records
changes in brightness. Repeated images let the experimenters track individual cells
while the animal moves. A trace reflects calcium dynamics and cannot resolve the exact
times or number of electrical spikes in a 10-second window.

### Animals and surgery

The five mice were male C57BL/6J adults aged 2 to 3 months.
An AAV2/9 viral vector delivered the gene for GCaMP6f under the hSyn promoter.
About two weeks later the researchers implanted electrodes and a gradient-index (GRIN)
lens to relay light between the brain and the microscope.

The lens was 0.5 mm wide and 4 mm long. Its placement was 1.9 mm anterior to bregma
and 0.7 mm lateral, with the tip 1.8 mm deep at a 10° insertion angle.
The mice had several weeks to recover and get used to wearing a dummy microscope.

### Acquisition

| Signal | Setup |
|---|---|
| Images | Head-mounted microscope weighing 2.45 g, 920 nm excitation, field of view about 519 × 450 µm |
| Image rate | 1.92 frames/s in mice 1–4 and 0.96 frames/s in mouse 5 because of an aging detector |
| EEG | Bilateral epidural screws over parietal cortex, cerebellar reference, 0.5–35 Hz filter |
| EMG | Wires in the neck muscles, 10–100 Hz filter |
| Electrical sampling | 1,000 samples/s for both EEG and EMG |

The image rate is slow compared with the electrical sampling rate. The 10-second
scoring window allows several frames to contribute to each cell measurement.

### Cage and recording schedule

The mice moved freely with a cable and slip ring in a 45 × 45 × 60 cm cage.
They had a nest, two running wheels and continuous access to food and water.
The cage followed a reversed light-dark cycle: dim light (20 lux) was on from 18:00 to 06:00. Recordings lasted about 12 to 25 hours.
Renewing the gel between the lens and microscope took several minutes and left gaps
between recording parts.

The researchers set the two acquisition computers to the same time before recording.
The files provide a start time for the electrical signals and timestamps for the images.
[Clock alignment](method.md#align-the-recordings) uses both to define a common time axis.

## From images to traces

The data authors corrected motion with NoRMCorre. Mask R-CNN, a neural network,
identified candidate cells, and two people checked the detections. For each cell,
the authors used a ring around it to estimate and subtract surrounding fluorescence.

The resulting trace, dF/F, expresses a change in fluorescence relative to a baseline.
The data paper names the mean fluorescence of the recording part as that baseline.
In the files used here most cells average 0.2 to 0.5 and not zero, so the baseline
seems to lie below that mean. It is a dimensionless measure, and this project relies
only on changes within a cell. The project starts with these traces and averages each cell separately within each window.

## Recordings used here

Only the first part of one recording per mouse is included. Mouse 4 had two recordings,
of which this project uses the first. The extracted parts total 30,511 windows
(about 85 hours). No window bridges a break for gel replacement.

| Mouse | Windows | Cells | Hours | Wake | NREM | REM | REM minutes |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9,038 | 117 | 25.1 | 50% | 44% | 7% | 103 |
| 2 | 4,159 | 60 | 11.6 | 36% | 51% | 13% | 89 |
| 3 | 4,094 | 85 | 11.4 | 61% | 34% | 5% | 36 |
| 4 | 4,367 | 152 | 12.1 | 50% | 42% | 8% | 59 |
| 5 | 8,853 | 112 | 24.6 | 52% | 40% | 9% | 129 |

Shares and durations come from the retained windows. Percentages round independently.
The [included files](../data/README.md) contain EEG band power, EMG variance
(both log transformed), cell means and state labels. Video and raw samples are omitted.

## Recording quality

- The first EEG channel is nearly flat in mouse 2. The analysis uses the second channel for every mouse.
- The data authors report about a 30% drop in image signal-to-noise ratio toward the end of a day, probably from photobleaching. Removing a slow trend cannot restore that loss.
- Light from nearby structures can remain after background subtraction. See [limits on interpretation](results.md#limitations).

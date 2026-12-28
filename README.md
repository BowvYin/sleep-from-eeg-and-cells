# Sleep scoring with EEG and single-neuron activity

Can signals from individual neurons help distinguish REM sleep from waking, when both can look similar in EEG?

In public recordings from five mice, adding cell activity to EEG raised mean REM precision from **49% to 76%** and kappa from **0.81 to 0.87** with a hidden Markov model. Similar gains held against a stronger EEG model that adds squared band powers (50% to 77% and 0.83 to 0.88). REM recall rose from 44% to 66% with the cells, but the stronger EEG model reached 66% without them. The comparison uses held-out half-hour blocks within each mouse. It evaluates offline scoring within the same recording.

## Results

| Signals | Each window alone | Majority vote | Hidden Markov model | REM recall | REM precision |
|---|---|---|---|---|---|
| EEG | 0.75 | 0.78 | 0.81 | 44% | 49% |
| EEG with squares | 0.74 | 0.78 | 0.83 | 66% | 50% |
| cells | 0.59 | 0.67 | 0.76 | 60% | 74% |
| EEG + cells | 0.81 | 0.84 | 0.87 | 66% | 76% |
| EEG with squares + cells | 0.81 | 0.84 | 0.88 | 68% | 77% |
| EEG + muscle | 0.86 | 0.87 | 0.87 | 78% | 59% |
| all three | 0.88 | 0.88 | 0.90 | 72% | 81% |

The first three score columns give mean Cohen’s kappa, where 1 is perfect agreement and 0 is chance agreement. The reference is the human-checked sleep scores. The two REM columns describe the hidden Markov model. Recall is the share of reference REM windows it detected. Precision is the share of its REM calls that the reference confirms. Each mouse contributes equally to the averages. EEG with squares adds the square of each band power and the product of each pair, which lets the linear model draw curved boundaries. The figure shows the other five rows.

![Human and model scores alongside cell activity in mouse 1, with comparisons across all five mice](results/sleep.png)

## Main findings

- Adding cells improved kappa and REM precision in every mouse, with or without squares in the EEG model. Recall improved in four.
- EEG with squares found as much REM as EEG and cells together, but about half of its REM calls were wrong.
- With the hidden Markov model, adding neck muscle activity to EEG gave about the same mean kappa as adding cells (0.87 each). Scored window by window, muscle was ahead (0.86 against 0.81). The reference scores were based on EEG and muscle activity, not on the cells.
- All three signals together gave the highest mean kappa (0.90) and led in four mice.
- With EEG and cells, the hidden Markov model beat both independent scoring and a five-window majority vote in every mouse.
- **278 of 526 cells** showed higher activity in REM than in the rest of the recording after drift removal and correction for multiple tests.

## Run it

Start Docker, then run these commands from the repository root.

```bash
make docker-test
make docker-demo
```

Both build one Python 3.12 image from [pinned packages](requirements-docker.txt) and run it on the bundled data with networking disabled.
The demo prints the table above and writes `results.json` and `sleep.png` to `artifacts/docker/`.
Add `OUTPUT_DIR=artifacts/review` to choose another folder.

- **Without Docker** — With Python 3.10 or newer, `make test` and `make demo` set up `.venv` as needed. The demo writes to `results/`.
- **Without Make** — Run `python3 -m venv .venv`, `.venv/bin/python -m pip install -r requirements.txt`, `.venv/bin/python -m pytest` and `.venv/bin/python demo.py` in order. Add `--output-dir artifacts/local` to the last command to write elsewhere.

## The experiment

This project uses about 85 hours of simultaneous recordings from five freely moving mice.
A head-mounted two-photon microscope tracked 60 to 152 cells per mouse in the prelimbic
area of the medial prefrontal cortex, a region implicated in REM regulation. A viral vector
delivered the gene for GCaMP6f, which fluoresces more brightly as calcium rises.
Epidural screws recorded parietal EEG and neck wires recorded muscle activity (EMG).
Two people checked the 10-second scores of the scoring software SleepSign against EEG and EMG. [Recording setup and data collection](docs/experiment.md)

## The method

Linear discriminant analysis scores each window. The hidden Markov model uses learned state transitions to score a sequence.
Training excludes held-out labels and signals, even when filtering cell traces for drift.
All mice use the same settings. [Method, tests and references](docs/method.md)

## Limits

- Five mice say little about variation between animals. Generalization to other animals is untested.
- The method changed once after the results were seen, and the stronger EEG model was added later as a harder comparison. Neither has been tested on new recordings.
- Scoring relies on future samples and runs offline after the recording ends.
- Both EEG models use four band powers from one channel. More channels or finer spectra may narrow the gain from cells.

[Full results and limitations](docs/results.md)

## Where to find what

| Topic | Files |
|---|---|
| Docs | [Experiment](docs/experiment.md) · [Method](docs/method.md) · [Results](docs/results.md) |
| Data | [Arrays and units](data/README.md) · [Preparation](prepare_data.py) |
| Code | [Analysis](demo.py) · [Signals, models and statistics](sleep_states/) |
| Tests | [Test suite](tests/) · [What the tests check](docs/method.md#what-the-tests-check) |

## Origin and license

The code implements published methods and is available under the [MIT License](LICENSE). I chose the question, the data, the method and the checks. The code and the documents were written with AI coding assistants under my direction. The derived public recordings retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

**Data citation** — Han J and others (2025). [24-hour simultaneous mPFC's miniature 2-photon imaging, EEG-EMG, and video recording during natural behaviors](https://doi.org/10.1038/s41597-025-05527-2). *Scientific Data* 12:1226. [G-Node dataset](https://doi.org/10.12751/g-node.1762hn)

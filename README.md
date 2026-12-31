# Listening to the Machine: Low-Cost Fault Detection from Industrial Network Traffic

This project detects faults in a PLC-controlled machine and names the component that probably failed. It only listens to a copy of the network traffic, so the PLC program does not have to be changed.

The method is tested on the public DAYPSCI v1 dataset, which contains eleven runs of a part marking station with injected sensor and valve faults.

![A normal cycle and a cycle in which valve YA+ is stuck off](docs/images/normal_and_faulty_cycle.png)

## Results

Eight test runs with 56 faulty and 144 other parts:

| | Network monitor | Fault flag of the PLC |
|---|---|---|
| Faulty parts detected | **52 of 56 (93 %)** | 26 of 56 (46 %) |
| Faulty components named | 52 of 57 (91 %) | not available |
| Parts with every fault named | 51 of 56 (91 %) | not available |
| Other parts flagged | 8 of 144 (6 %) | 3 of 144 (2 %) |

- An alarm or PLC flag counts only for the part during which it was raised.
- The other four faults also raised an alarm with the right component, but already during the part before. If the known fault times are used to assign these alarms afterwards, the monitor reaches 56 of 56 and flags 2 other parts, and the PLC reaches 29 of 56 and flags none. This retrospective count is not possible during operation.
- One part has two faults. The monitor names one component per cycle, so it found only one of them.
- The advantage over the PLC flag comes mainly from delays: 23 of 23 faulty parts against 1 of 23. For all other faults the monitor found 29 of 33 and the PLC flag 25 of 33. The control program does not supervise the duration of a step, so delays give it no reason to react.
- For the 26 faults found by both, the alarm came a median of 7.7 s before the fault flag of the PLC. This is an earlier detection of an existing fault, not a prediction.
- These rates are probably optimistic. The data of all runs had been explored before the test runs were set apart, and the machine is partly simulated. The notebooks discuss all limitations.

![Faults found in each test run](docs/images/faults_found_by_run.png)

The monitor is also compared with a simple baseline, which only checks whether a cycle is finished in time, and in version 2 with two machine learning methods (averages of five repetitions):

| | Network monitor | Cycle time baseline | Isolation Forest | Random Forest |
|---|---|---|---|---|
| Faulty parts detected (of 56) | 52 | 46 | 48 | 36 |
| Faulty components named (of 57) | 52 | 0 | 25 | 27 |
| Other parts flagged (of 144) | 8 | 7 | 81 | 11 |

The baseline finds most of the faulty parts, but it cannot name a component. For the 46 faults found by both, its alarm came a median of 13.4 s after that of the monitor.

![Comparison of the methods](docs/images/method_comparison.png)

## Installation

Python 3.11 or newer is recommended. The project was tested with Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS and Linux
pip install -r requirements.txt
```

## Usage

Run the complete analysis, including the baseline, the machine learning comparison and the test of other settings. All tables, charts and the SQLite database are written to the folder `results`:

```
python main.py
```

Open the dashboard, which is built with Panel and Bokeh. It runs locally, opens in the browser and is stopped with Ctrl+C:

```
python dashboard.py
```

It replays any recorded run part by part. The signals, the alarm of the monitor and the fault flag of the PLC appear at the moment at which they occurred. While the replay is paused, any part can be selected and is shown completely. The dashboard also contains the results of all test runs. It is not connected to a machine.

The layout follows the example [Model Serving Monitor](https://panel.holoviz.org/gallery/model_serving_monitor.html) in the app gallery of Panel.

![Dashboard with the replay of a part in which valve YC+ is stuck off](docs/images/dashboard.png)

Run the unit tests:

```
python -m unittest
```

Open the notebooks, which explain every step and discuss the results:

```
jupyter lab notebooks
```

| Notebook | Content |
|---|---|
| `v1_network_monitor.ipynb` | The network monitor and its evaluation |
| `v2_with_machine_learning.ipynb` | The same, with the machine learning comparison in section 14 |

GitHub does not display the interactive Bokeh charts. They appear when a notebook is run, and they need an internet connection.

## Structure

```
main.py                 runs the complete analysis
dashboard.py            replays the runs in the browser (Panel)
machines/daypsci.json   settings of the monitored machine
machine_monitor/
    config.py           file locations and settings of the analysis
    machine.py          reads and checks the machine file
    exceptions.py       own exception classes
    capture.py          reads network captures (pcapng)
    signals.py          decodes sensor and valve signals
    plc_log.py          reads and cleans the PLC event logs
    database.py         SQLite database through SQLAlchemy
    sources.py          network and PLC log as interchangeable sources
    cycles.py           splits cycles and learns the normal cycle (three tolerance models)
    detection.py        sequence and timing detectors
    diagnosis.py        names the failed component
    baseline.py         cycle time limit as a simple comparison
    variants.py         tests other detectors, tolerances and look-ahead steps
    evaluation.py       compares results with the injected faults
    learning.py         Isolation Forest and Random Forest
    charts.py           Bokeh charts
notebooks/              versions 1 and 2 with explanations
tests/                  unit tests
data/plc_logs/          PLC event logs of the dataset
data/network/           signal data extracted from the network captures
docs/images/            images for this page
```

## Settings for another machine

Everything that belongs to the DAYPSCI station is in `machines/daypsci.json`: the network addresses and positions of the signals, their codes in the PLC log, the event that starts a cycle, and the valve behind each movement. A machine with a fixed step order can be described in a second file, which is selected through `MACHINE_FILE` in `config.py`. The names of the runs and the test runs are also set there. Only the DAYPSCI station has been tested.

## Data

The data come from:

> Martín-Fraile, J. V., Basurto, N., Sierra-García, J. E., & Herrero, Á. (2026). *DAYPSCI v1: An Event-Based Dataset of Fault Injection Scenarios in PLC-Controlled Industrial Cyber-Physical Systems* (Version 1) [Dataset]. Universidad de Burgos. https://doi.org/10.71486/2drf-1g53

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `data/plc_logs` are unchanged copies. The files in `data/network` were derived from the original captures: every frame with an unchanged payload was removed, and `sample_run_01.pcapng` contains the first 12 seconds of run 01.

The original captures (1.6 GB) are not included. To repeat the extraction, download them from the dataset page and run:

```
python main.py --captures path/to/captures
```

# Listening to the Machine: Low-Cost Fault Detection from Industrial Network Traffic

This project detects faults in a PLC-controlled machine and names the component that probably failed. It only listens to a copy of the network traffic, so the PLC program does not have to be changed.

The method is tested on the public DAYPSCI v1 dataset, which contains eleven runs of a part marking station with injected sensor and valve faults.

![A normal cycle and a cycle in which valve YA+ is stuck off](docs/images/normal_and_faulty_cycle.png)

## Results

Eight test runs with 56 faulty and 144 other parts:

| | Network monitor | Strict count | Fault flag of the PLC |
|---|---|---|---|
| Faults detected | 56 | 52 | 29 |
| Correct component named | 56 | 52 | not available |
| Other parts flagged | 2 | 8 | 0 |

- The strict count credits an alarm to a fault only if it occurs in the cycle of the faulty part.
- For the 29 faults found by both, the alarm came a median of 7.6 s before the fault flag of the PLC.
- These rates are probably optimistic. The data of all runs had been explored before the test runs were set apart, and the machine is partly simulated. The notebooks discuss all limitations.

![Faults found in each test run](docs/images/faults_found_by_run.png)

Version 2 also compares the monitor with two machine learning methods (averages of five repetitions):

| | Network monitor | Isolation Forest | Random Forest |
|---|---|---|---|
| Faults detected | 56 | 53 | 37 |
| Correct component named | 56 | 20 | 26 |
| Other parts flagged | 2 | 58 | 8 |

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

Run the complete analysis. All tables, charts and the SQLite database are written to the folder `results`:

```
python main.py
```

Open the dashboard. It runs locally, opens in the browser and is stopped with Ctrl+C:

```
python dashboard.py
```

It shows the key results and the signals of any part, together with the alarm of the monitor and the fault flag of the PLC.

![Dashboard with key results and the signals of one part](docs/images/dashboard.png)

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
dashboard.py            shows the results in the browser
machine_monitor/
    config.py           settings and component list
    exceptions.py       own exception classes
    capture.py          reads network captures (pcapng)
    signals.py          decodes sensor and valve signals
    plc_log.py          reads and cleans the PLC event logs
    database.py         SQLite database through SQLAlchemy
    sources.py          network and PLC log as interchangeable sources
    cycles.py           splits cycles and learns the normal cycle
    detection.py        sequence and timing detectors
    diagnosis.py        names the failed component
    evaluation.py       compares results with the injected faults
    learning.py         Isolation Forest and Random Forest
    charts.py           Bokeh charts
notebooks/              versions 1 and 2 with explanations
tests/                  unit tests
data/plc_logs/          PLC event logs of the dataset
data/network/           signal data extracted from the network captures
docs/images/            images for this page
```

## Data

The data come from:

> Martín-Fraile, J. V., Basurto, N., Sierra-García, J. E., & Herrero, Á. (2026). *DAYPSCI v1: An Event-Based Dataset of Fault Injection Scenarios in PLC-Controlled Industrial Cyber-Physical Systems* (Version 1) [Dataset]. Universidad de Burgos. https://doi.org/10.71486/2drf-1g53

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in `data/plc_logs` are unchanged copies. The files in `data/network` were derived from the original captures: every frame with an unchanged payload was removed, and `sample_run_01.pcapng` contains the first 12 seconds of run 01.

The original captures (1.6 GB) are not included. To repeat the extraction, download them from the dataset page and run:

```
python main.py --captures path/to/captures
```

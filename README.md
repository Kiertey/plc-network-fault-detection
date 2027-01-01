# Oil Well Fault Detection

Does a machine learning fault detector still work on an offshore oil well that it has never seen? And how long does it stay accurate? This program answers both questions with the public 3W dataset by Petrobras.

![Dashboard](docs/images/dashboard.png)

## Main results

| | First version | Improved |
|---|---|---|
| New wells, score | 0.67 | **0.83** |
| New wells, normal windows with a false alarm | 28 % | **14 %** |
| New wells, fault windows missed | 38 % | **20 %** |
| Known wells, recordings separate, score | 0.79 | **0.87** |
| Known wells, hours mixed, score | 0.96 | **0.965** |

* The **score** is the mean of two shares: normal windows without an alarm and fault windows found. Each share is calculated per fault type and well and then averaged, so that long recordings do not dominate.
* If every window counts the same, 74 % are judged correctly on new wells. If other wells had been drawn, the score could lie between 0.77 and 0.89 (95 % range).
* The detector gets older: false alarms rise from about 2 to 6 % in the first week after learning a well to 47 % after more than a year.
* The improvements were also added one by one (`results/steps.csv`). Comparing each well with its own recent past brings the largest gain (0.67 to 0.78). A second detector and an own alarm limit for each well raise it to 0.825.
* Training with the simulated recordings of the dataset completes the improved version (0.83): it misses fewer faults (28 % to 20 %), with more false alarms (7 % to 14 %). All scores are measured on real wells.
* Other models in the improved version score lower on new wells (`results/models.csv`): gradient boosting 0.81, random forest 0.80, logistic regression 0.75 and a neural network 0.70, compared with 0.83 for the extremely randomised trees. The first two are so close that other wells could change the order.

## Installation

Python 3.11 or newer is needed. First get the program with Git:

```
git clone https://github.com/Kiertey/offshore-well-fault-drift.git
cd offshore-well-fault-drift
```

Without Git, choose **Code > Download ZIP** on the GitHub page, unzip the file and open a terminal in the unzipped folder.

Then install the packages:

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (macOS, Linux)
pip install -r requirements.txt
```

## Use

```
python main.py --show           print the saved results
python main.py                  run all tests again (about ten minutes on four processor cores)
python main.py --models         only compare the trees with other models (about 20 minutes)
python dashboard.py             open the dashboard in the browser
python -m unittest              run the unit tests
```

`main.py` writes an SQLite database, tables (CSV) and charts (HTML) to `results/`. The saved results are included, so the dashboard works at once. The dashboard replays recorded data. It is not connected to a well.

## Structure

```
main.py                 runs all tests and saves the results
dashboard.py            Panel dashboard
prepare_data.py         rebuilds data/ from the original 3W files
well_monitor/
    config.py           sensors, fault types, settings
    exceptions.py       errors of this package
    recordings.py       RecordingSource with RealWells and SimulatedWells
    features.py         description of one-hour windows, learning period
    detectors.py        Detector with FirstVersion, RecentPast, OwnNormal, CombinedDetector
    evaluation.py       TestPlan with NewWells and two tests on known wells, measures, Evaluator
    models.py           comparison with other models
    selection.py        choice of the method without the test wells
    ageing.py           false alarms by age, learning a well again
    database.py         DatabaseManager (SQLAlchemy, SQLite)
    charts.py           Visualizer (Bokeh)
notebooks/
    0_data_exploration.ipynb    what the data contain and what follows for the detector
    1_first_trial.ipynb         how the problem was found
    2_improved_version.ipynb    how the detector was improved
    3_difficult_wells.ipynb     why seven wells raise most false alarms
tests/                  unit tests
data/                   recordings with one value per minute
results/                database, tables and charts
```

## Method in short

1. Every 30 minutes, the detector looks at the last hour of 13 sensors. It never looks ahead.
2. The **first version** uses plain sensor values.
3. The **improved version** averages two detectors. One compares the last hour with the earlier part of the recording, the other also with the first normal hours of the same well (the learning period, at most about one day). Both also learn from simulated faults. Each well gets its own alarm limit.
4. In the main test, all data of a well are either in the training or in the test. This is repeated for five random groupings of the 40 wells.

## Data and licences

The recordings come from the [3W dataset 2.0.0](https://github.com/petrobras/3W) by Petrobras (CC BY 4.0). `prepare_data.py` reduced them to one value per minute and removed readings above one billion. Please cite: Vaz Vargas, R. E., et al. (2026). *Scientific Data, 13*(1), 949. https://doi.org/10.1038/s41597-026-07225-z

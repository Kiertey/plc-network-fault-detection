"""File locations, fixed settings and the component list."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LOG_DIR = DATA_DIR / "plc_logs"
NETWORK_DIR = DATA_DIR / "network"
SAMPLE_CAPTURE = NETWORK_DIR / "sample_run_01.pcapng"

NORMAL_RUN = 1
TEST_RUNS = (3, 4, 5, 6, 7, 9, 10, 11)
TOLERANCE_FACTOR = 3.0  # tolerance = factor x largest deviation in the normal run

RUN_NAMES = {
    1: "Normal operation",
    2: "Sensor stuck at 0",
    3: "Sensor stuck at 1",
    4: "Sensor delay",
    5: "Sensor noise",
    6: "Sensor glitch",
    7: "Growing B2 delay",
    8: "Valve stuck off",
    9: "Valve stuck on",
    10: "Valve delay",
    11: "Sensor and valve faults",
}

SENSOR_CODES = {1: "a0", 2: "a1", 3: "b0", 4: "b1", 5: "c0", 6: "c1", 7: "B1", 8: "B2"}
VALVE_CODES = {1: "YA+", 2: "YA-", 3: "YB+", 4: "YB-", 5: "YC+", 6: "YC-"}

COMPONENTS = pd.DataFrame(
    [
        ("a0", "sensor", "Loading cylinder A is retracted"),
        ("a1", "sensor", "Loading cylinder A is extended"),
        ("b0", "sensor", "Marking cylinder B is retracted"),
        ("b1", "sensor", "Marking cylinder B is extended"),
        ("c0", "sensor", "Ejection cylinder C is retracted"),
        ("c1", "sensor", "Ejection cylinder C is extended"),
        ("B1", "sensor", "Part is waiting at the loading position"),
        ("B2", "sensor", "Part is present at the marking position"),
        ("YA+", "valve", "Extends loading cylinder A"),
        ("YA-", "valve", "Retracts loading cylinder A"),
        ("YB+", "valve", "Extends marking cylinder B"),
        ("YB-", "valve", "Retracts marking cylinder B"),
        ("YC+", "valve", "Extends ejection cylinder C"),
        ("YC-", "valve", "Retracts ejection cylinder C"),
    ],
    columns=["name", "kind", "description"],
)

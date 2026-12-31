"""File locations, fixed settings and the monitored machine."""

from pathlib import Path

from machine_monitor.machine import MachineProfile

ROOT = Path(__file__).resolve().parent.parent
MACHINE_FILE = ROOT / "machines" / "daypsci.json"  # everything that belongs to one machine
DATA_DIR = ROOT / "data"
LOG_DIR = DATA_DIR / "plc_logs"
NETWORK_DIR = DATA_DIR / "network"
SAMPLE_CAPTURE = NETWORK_DIR / "sample_run_01.pcapng"

NORMAL_RUN = 1
TEST_RUNS = (3, 4, 5, 6, 7, 9, 10, 11)
DELAY_RUNS = (4, 7, 10)  # test runs in which signals only come too late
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

MACHINE = MachineProfile.load(MACHINE_FILE)
COMPONENTS = MACHINE.components

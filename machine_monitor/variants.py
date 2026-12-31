"""Evaluate other settings of the monitor and the simple baseline on the test runs."""

from __future__ import annotations

from functools import partial

import pandas as pd

from machine_monitor.baseline import CycleTimeBaseline
from machine_monitor.config import NORMAL_RUN
from machine_monitor.cycles import CycleSplitter, MadToleranceModel, NormalCycleModel, StepToleranceModel
from machine_monitor.detection import SequenceDetector, TimingDetector
from machine_monitor.diagnosis import build_diagnoser, diagnose_source
from machine_monitor.evaluation import Evaluator, ReferenceData
from machine_monitor.sources import SignalSource


class VariantStudy:
    """Show how much the result depends on single design decisions."""

    def __init__(self, source: SignalSource, reference: ReferenceData):
        """Set the signals and the reference data that all variants share."""
        self.source = source
        self.reference = reference

    def evaluate(self, diagnoser) -> Evaluator:
        """Apply a diagnoser to all runs and compare the result with the injected faults."""
        return Evaluator(self.reference.evaluate(diagnose_source(self.source, diagnoser)))

    def baseline(self) -> Evaluator:
        """Return the evaluation of the cycle time baseline."""
        cycles = [cycle.events for cycle in CycleSplitter().split(self.source.events(NORMAL_RUN))]
        return self.evaluate(CycleTimeBaseline().fit(cycles))

    def table(self) -> pd.DataFrame:
        """Return the counts for other detectors, tolerances and numbers of look-ahead steps."""
        both = (SequenceDetector, TimingDetector)
        variants = {
            "Sequence detector alone": (NormalCycleModel(), (SequenceDetector,)),
            "Timing detector alone": (NormalCycleModel(), (TimingDetector,)),
            **{f"Both detectors, factor {factor}": (NormalCycleModel(factor), both)
               for factor in (1, 2, 3, 5, 10)},
            **{f"Tolerance per step, at least {limit} ms": (StepToleranceModel(3, limit), both)
               for limit in (20, 100)},
            **{f"MAD per step, at least {limit} ms": (MadToleranceModel(3, limit), both)
               for limit in (20, 100)},
            **{f"Look-ahead of {steps} steps":
               (NormalCycleModel(), (partial(SequenceDetector, look_ahead=steps), TimingDetector))
               for steps in range(6)},
        }
        rows = {name: self.evaluate(build_diagnoser(self.source, model, detectors)).counts()
                for name, (model, detectors) in variants.items()}
        return pd.DataFrame(rows).T.drop(columns="Median lead (s)").astype(int)

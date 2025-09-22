from typing import Any

import pandas as pd

from app.modules.solver import ModuleSolver
from dataclasses import dataclass


@dataclass
class CANNSolver(ModuleSolver):

    def setup_solver(self, *args, **kwargs):
        pass

    def fit(self, data: pd.DataFrame):
        pass

    def predict(self, data: pd.DataFrame, optimized_params: Any):
        pass

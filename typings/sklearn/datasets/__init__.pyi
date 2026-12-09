"""Partial stubs for sklearn.datasets: just load_digits, which this project uses.

scikit-learn ships without type hints, so these describe what load_digits()
returns for the default arguments."""

import numpy as np
from numpy.typing import NDArray

class DigitsBunch:
    images: NDArray[np.float64]  # shape (1797, 8, 8), grey levels 0..16
    data: NDArray[np.float64]  # shape (1797, 64), the same images flattened
    target: NDArray[np.int_]  # shape (1797,), the digit each image shows
    target_names: NDArray[np.int_]  # [0, 1, ..., 9]
    DESCR: str

def load_digits(*, n_class: int = 10) -> DigitsBunch: ...

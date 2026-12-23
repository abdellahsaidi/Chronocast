import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import registry  # noqa: E402
from services.preprocessing import valider_serie  # noqa: E402


@pytest.fixture
def serie():
    """48 mois : tendance + saisonnalité + bruit reproductible."""
    t = np.arange(48)
    bruit = np.random.default_rng(0).normal(0, 1, 48)
    return valider_serie(pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=48, freq="MS"),
        "valeur": 100 + 1.5 * t + 10 * np.sin(2 * np.pi * t / 12) + bruit,
    }))


@pytest.fixture(autouse=True)
def registre_propre():
    registry.reinitialiser()
    yield
    registry.reinitialiser()

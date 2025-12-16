import os
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler

# Import functions under test
from src.LSTM_Training.LSTM_Energy_Only import (
    LoadAndProcessCSV,
    makeScalerAndNormalizeData,
    create_sequences,
    stackHouseholds,
    numeric_cols,
)


def make_fake_csv(tmp_path):
    """
    Create a small synthetic CSV file for testing.

    Purpose:
    - Ensures LoadAndProcessCSV can read a CSV file.
    - Uses only one numeric feature (energy).
    """
    data = {
        "LCLid": ["A"] * 50,
        "datetime": pd.date_range("2023-01-01", periods=50, freq="h"),
        "energy(kWh/hh)": np.linspace(1, 100, 50),
    }

    df = pd.DataFrame(data)
    csv_path = tmp_path / "fake.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def make_fake_households():
    """
    Create synthetic household data.

    Purpose:
    - One household
    - One feature (energy only)
    """
    return {
        "A": np.linspace(0, 10, 50).reshape(-1, 1),
    }


def test_load_and_process_csv(tmp_path):
    """
    Test LoadAndProcessCSV.

    Verifies:
    - CSV is read correctly.
    - Data is grouped by household ID.
    - Output arrays have exactly one feature.
    """
    csv_path = make_fake_csv(tmp_path)
    households = LoadAndProcessCSV(csv_path)

    assert isinstance(households, dict)
    assert all(isinstance(v, np.ndarray) for v in households.values())
    assert all(v.shape[1] == 1 for v in households.values())


def test_make_scaler_and_normalize_data(tmp_path):
    """
    Test makeScalerAndNormalizeData.

    Verifies:
    - Values are normalized to [0, 1].
    - Scalers are saved to disk.
    - Saved scaler is a MinMaxScaler.
    """
    households = make_fake_households()
    households_scaled, scalers = makeScalerAndNormalizeData(households)

    for arr in households_scaled.values():
        assert np.all(arr >= 0)
        assert np.all(arr <= 1)

    assert os.path.exists("scalers.pkl")
    with open("scalers.pkl", "rb") as f:
        loaded_scalers = pickle.load(f)

    assert isinstance(loaded_scalers["energy(kWh/hh)"], MinMaxScaler)


def test_create_sequences_shapes():
    """
    Test create_sequences.

    Verifies:
    - Sliding window logic.
    - Correct LSTM-compatible shapes.
    """
    data = np.random.rand(54, len(numeric_cols))  # 54 timesteps, 1 feature
    X, y = create_sequences(data)

    assert X.shape[0] == len(data) - 48
    assert X.shape[1] == 48
    assert X.shape[2] == 1
    assert y.shape[0] == len(data) - 48


def test_stack_households_shapes():
    """
    Test stackHouseholds.

    Verifies:
    - Household data is stacked correctly.
    - Output shapes match model expectations.
    """
    households = make_fake_households()
    X, y = stackHouseholds(households)

    assert X.ndim == 3  # (samples, timesteps, features)
    assert y.ndim == 2
    assert y.shape[1] == 1

    assert X.shape[2] == 1

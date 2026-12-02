import pandas as pd
import pytest

from src.data import (FAILURE_TYPE, FEATURES, NO_FAILURE, TARGET, load_dataset, prepare_features,
                      remove_contradictions, split)
from src.rules import LEVELS, level


@pytest.fixture(scope="module")
def df():
    return load_dataset()


def kaggle_rows():
    return pd.DataFrame({
        "UDI": [1, 2, 3, 4],
        "Product ID": ["M1", "L2", "H3", "L4"],
        "Type": ["M", "L", "H", "L"],
        "Air temperature [K]": [298.1, 298.2, 298.1, 300.0],
        "Process temperature [K]": [308.6, 308.7, 308.5, 309.0],
        "Rotational speed [rpm]": [1551, 1408, 1498, 1300],
        "Torque [Nm]": [42.8, 46.3, 49.4, 60.0],
        "Tool wear [min]": [0, 3, 5, 200],
        "Target": [0, 1, 0, 1],
        "Failure Type": [NO_FAILURE, NO_FAILURE, "Random Failures", "Overstrain Failure"],
    })


def test_kaggle_format_and_cleaning():
    d = prepare_features(kaggle_rows())
    assert "UDI" not in d and "Product ID" not in d
    assert set(FEATURES) <= set(d.columns)
    clean, n_bad = remove_contradictions(d)
    assert n_bad == 2
    assert clean[FAILURE_TYPE].tolist() == [NO_FAILURE, "Overstrain Failure"]


def test_no_contradictions_left(df):
    has_type = df[FAILURE_TYPE] != NO_FAILURE
    assert (has_type == (df[TARGET] == 1)).all()


def test_targets_not_in_features():
    assert TARGET not in FEATURES and FAILURE_TYPE not in FEATURES


def test_derived_features(df):
    row = df.iloc[0]
    assert row["temp_diff"] == pytest.approx(row["process_temp"] - row["air_temp"])
    assert row["power"] == pytest.approx(row["torque"] * row["speed"] * 2 * 3.141592653589793 / 60)


def test_split_is_stratified(df):
    train, test = split(df)
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.005
    assert not set(train.index) & set(test.index)


def test_levels():
    edges = [1, 2, 3, 4]
    assert level(0, edges) == LEVELS[0]
    assert level(2.5, edges) == LEVELS[2]
    assert level(10, edges) == LEVELS[-1]


def test_tickets_db(tmp_path):
    from src import db
    path = tmp_path / "t.db"
    tid = db.add_ticket("Верстат-01", "Високий", "перевірка", risk=0.9, anomaly=True,
                        readings={"torque": 60.0}, path=path)
    db.set_status(tid, "В роботі", path=path)
    rows = db.list_tickets(path=path)
    assert len(rows) == 1 and rows[0]["status"] == "В роботі" and rows[0]["anomaly"] == 1
    assert db.list_tickets("Нова", path=path) == []

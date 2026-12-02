# Завантаження і підготовка даних (AI4I 2020 / Machine Predictive Maintenance)
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
DEFAULT_CSV = DATA_DIR / "ai4i2020.csv"

SEED = 42
NO_FAILURE = "No Failure"

# в UCI-версії замість Failure Type є окремі прапорці;
# якщо їх кілька в одному рядку, береться перший за цим порядком
FAILURE_FLAGS = {
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "TWF": "Tool Wear Failure",
    "RNF": "Random Failures",
}

FAILURE_UA = {
    "No Failure": "Без відмови",
    "Heat Dissipation Failure": "Відмова тепловідведення",
    "Power Failure": "Відмова за потужністю",
    "Overstrain Failure": "Перевантаження",
    "Tool Wear Failure": "Знос інструменту",
    "Random Failures": "Випадкова відмова",
}

RENAME = {
    "Type": "type",
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "process_temp",
    "Rotational speed [rpm]": "speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Target": "target",
    "Machine failure": "target",
    "Failure Type": "failure_type",
}

TYPE_MAP = {"L": 0, "M": 1, "H": 2}

RAW_FEATURES = ["air_temp", "process_temp", "speed", "torque", "tool_wear"]
FEATURES = ["type_code"] + RAW_FEATURES + ["power", "temp_diff", "strain"]
TARGET = "target"
FAILURE_TYPE = "failure_type"

FEATURE_NAMES_UA = {
    "type_code": "Тип виробу",
    "air_temp": "Температура повітря, K",
    "process_temp": "Температура процесу, K",
    "speed": "Швидкість обертання, об/хв",
    "torque": "Крутний момент, Н·м",
    "tool_wear": "Знос інструменту, хв",
    "power": "Потужність, Вт",
    "temp_diff": "Різниця температур, K",
    "strain": "Навантаження (знос × момент)",
}


def load_raw(path=DEFAULT_CSV):
    return pd.read_csv(path, encoding="utf-8-sig")


def standardize(df):
    """Перейменовує стовпці (Kaggle або UCI формат) і прибирає UDI / Product ID."""
    df = df.rename(columns=lambda c: str(c).strip())
    if "Failure Type" not in df.columns and set(FAILURE_FLAGS) <= set(df.columns):
        ft = np.full(len(df), NO_FAILURE, dtype=object)
        for flag in reversed(list(FAILURE_FLAGS)):
            ft = np.where(df[flag] == 1, FAILURE_FLAGS[flag], ft)
        df["Failure Type"] = ft
    df = df.rename(columns=RENAME)
    drop = [c for c in ["UDI", "Product ID", *FAILURE_FLAGS] if c in df.columns]
    return df.drop(columns=drop)


def add_features(df):
    df = df.copy()
    df["type"] = df["type"].astype(str).str.strip().str.upper()
    bad = ~df["type"].isin(TYPE_MAP)
    if bad.any():
        raise ValueError(f"Невідомий тип виробу: {df.loc[bad, 'type'].unique().tolist()}")
    df["type_code"] = df["type"].map(TYPE_MAP)
    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col]).astype(float)
    # P = M * w, w = 2*pi*n/60
    df["power"] = df["torque"] * df["speed"] * 2 * np.pi / 60
    df["temp_diff"] = df["process_temp"] - df["air_temp"]
    # перевантаження виникає, коли знос * момент перевищує поріг
    df["strain"] = df["tool_wear"] * df["torque"]
    return df


def remove_contradictions(df):
    """Рядки, де Target=1 а тип 'No Failure', або навпаки."""
    has_type = df[FAILURE_TYPE] != NO_FAILURE
    bad = ((df[TARGET] == 1) & ~has_type) | ((df[TARGET] == 0) & has_type)
    return df[~bad].reset_index(drop=True), int(bad.sum())


def prepare_features(df):
    """Для прогнозу: мітки не потрібні."""
    df = standardize(df)
    missing = [c for c in ["type"] + RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Не вистачає стовпців: {missing}")
    df = df.dropna(subset=["type"] + RAW_FEATURES).reset_index(drop=True)
    return add_features(df)


def load_dataset(path=DEFAULT_CSV, verbose=False):
    df = prepare_features(load_raw(path))
    df[TARGET] = df[TARGET].astype(int)
    df, n_bad = remove_contradictions(df)
    if verbose:
        print(f"Рядків: {len(df)}, видалено суперечливих: {n_bad}")
    return df


def split(df, test_size=0.2, seed=SEED):
    """Стратифікований поділ за типом відмови."""
    strat = df[FAILURE_TYPE]
    counts = strat.value_counts()
    # клас з одним прикладом стратифікувати не можна
    strat = strat.where(~strat.isin(counts[counts < 2].index), NO_FAILURE)
    return train_test_split(df, test_size=test_size, stratify=strat, random_state=seed)


if __name__ == "__main__":
    d = load_dataset(verbose=True)
    print(d[FAILURE_TYPE].value_counts())

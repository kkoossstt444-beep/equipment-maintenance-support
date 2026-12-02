# Дві окремі задачі:
#   1) бінарна - буде відмова чи ні (target)
#   2) багатокласова - тип відмови (failure_type)
# Обидві моделі бачать тільки FEATURES, ціль однієї задачі не йде в ознаки іншої.
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import (FAILURE_TYPE, FEATURES, MODELS_DIR, NO_FAILURE, REPORTS_DIR, SEED, TARGET,
                   load_dataset, split)

MIN_CLASS_SIZE = 10
DEPTHS = [4, 6, 8, 10, 12, None]
WEIGHTS = ["balanced", "sqrt"]

assert TARGET not in FEATURES and FAILURE_TYPE not in FEATURES


def class_weight(y, mode):
    # sqrt - м'якший варіант balanced, менше хибних тривог
    if mode == "sqrt":
        counts = y.value_counts()
        return ((counts.max() / counts) ** 0.5).to_dict()
    return mode


def make_tree(depth, cw):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=3,
                                  class_weight=cw, random_state=SEED)


def make_mlp():
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=800, random_state=SEED),
    )


def oversample(X, y, ratio=0.25):
    # у MLPClassifier немає class_weight, тому рідкісні класи просто дублюємо
    rng = np.random.default_rng(SEED)
    target_n = int(y.value_counts().max() * ratio)
    idx = []
    for _, cls_idx in y.groupby(y).groups.items():
        cls_idx = np.asarray(cls_idx)
        idx.append(cls_idx)
        if len(cls_idx) < target_n:
            idx.append(rng.choice(cls_idx, target_n - len(cls_idx)))
    idx = np.concatenate(idx)
    return X.loc[idx], y.loc[idx]


def best_threshold(y, proba):
    # поріг з найкращим F1 для класу "відмова" на валідації
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[np.argmax(f1s)])


def binary_metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "failure_recall": recall_score(y, pred, zero_division=0),
        "failure_precision": precision_score(y, pred, zero_division=0),
        "false_alarm_rate": fp / (fp + tn),
    }


def multi_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    real, alarm = y != NO_FAILURE, pred != NO_FAILURE
    return {
        "macro_f1": f1_score(y, pred, average="macro"),
        "failure_recall": alarm[real].mean(),  # будь-який тип відмови = спрацювання
        "failure_precision": real[alarm].mean() if alarm.any() else 0.0,
        "false_alarm_rate": alarm[~real].mean(),
        "type_accuracy_on_failures": (pred[real] == y[real]).mean(),
    }


def save_confusion(y, pred, labels, name):
    cm = confusion_matrix(y, pred, labels=labels)
    pd.DataFrame(cm, index=[f"true: {l}" for l in labels],
                 columns=[f"pred: {l}" for l in labels]).to_csv(
        REPORTS_DIR / f"confusion_{name}.csv", encoding="utf-8-sig")


def train_binary(train, val, test):
    Xtr, ytr = train[FEATURES], train[TARGET]
    Xval, yval = val[FEATURES], val[TARGET]
    Xte, yte = test[FEATURES], test[TARGET]

    best = None
    for depth in DEPTHS:
        for w in WEIGHTS:
            m = make_tree(depth, class_weight(ytr, w)).fit(Xtr, ytr)
            p = m.predict_proba(Xval)[:, 1]
            t = best_threshold(yval, p)
            score = f1_score(yval, (p >= t).astype(int))
            if best is None or score > best[0]:
                best = (score, m, t, f"max_depth={depth}, class_weight={w}")
    _, tree, tree_t, tree_params = best

    mlp = make_mlp().fit(Xtr, ytr)
    mlp_t = best_threshold(yval, mlp.predict_proba(Xval)[:, 1])

    rows, models = [], {}
    for name, model, t, params in [
        ("DecisionTree", tree, tree_t, tree_params + ", поріг"),
        ("MLP", mlp, mlp_t, "(64, 32), поріг"),
    ]:
        pred = (model.predict_proba(Xte)[:, 1] >= t).astype(int)
        rows.append({"task": "Target", "model": name, "params": params,
                     "threshold": round(t, 2), **binary_metrics(yte, pred)})
        save_confusion(yte, pred, [0, 1], f"target_{name.lower()}")
        models[name] = (model, t)
    return rows, models


def train_multi(train, val, test, classes):
    train, val, test = [d[d[FAILURE_TYPE].isin(classes)] for d in (train, val, test)]
    Xtr, ytr = train[FEATURES], train[FAILURE_TYPE]
    Xval, yval = val[FEATURES], val[FAILURE_TYPE]
    Xte, yte = test[FEATURES], test[FAILURE_TYPE]

    best = None
    for depth in DEPTHS:
        for w in WEIGHTS:
            m = make_tree(depth, class_weight(ytr, w)).fit(Xtr, ytr)
            score = f1_score(yval, m.predict(Xval), average="macro")
            if best is None or score > best[0]:
                best = (score, m, f"max_depth={depth}, class_weight={w}")
    _, tree, tree_params = best

    mlp = make_mlp().fit(*oversample(Xtr, ytr))

    rows, models = [], {}
    for name, model, params in [
        ("DecisionTree", tree, tree_params),
        ("MLP", mlp, "(64, 32), oversampling"),
    ]:
        pred = model.predict(Xte)
        rows.append({"task": "Failure Type", "model": name, "params": params,
                     "threshold": None, **multi_metrics(yte, pred)})
        save_confusion(yte, pred, classes, f"type_{name.lower()}")
        models[name] = model
    return rows, models


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_dataset(verbose=True)
    train_full, test = split(df)
    train, val = split(train_full)

    counts = df[FAILURE_TYPE].value_counts()
    classes = [NO_FAILURE] + sorted(c for c, n in counts.items()
                                    if c != NO_FAILURE and n >= MIN_CLASS_SIZE)
    excluded = {c: int(n) for c, n in counts.items() if c not in classes}
    if excluded:
        print("Замало прикладів, клас не використовується:", excluded)

    b_rows, b_models = train_binary(train, val, test)
    m_rows, m_models = train_multi(train, val, test, classes)

    metrics = pd.DataFrame(b_rows + m_rows).round(4)
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False, encoding="utf-8-sig")

    for name, (model, _) in b_models.items():
        joblib.dump(model, MODELS_DIR / f"target_{name.lower()}.joblib")
    for name, model in m_models.items():
        joblib.dump(model, MODELS_DIR / f"type_{name.lower()}.joblib")

    meta = {
        "features": FEATURES,
        "target_best": max(b_rows, key=lambda r: r["macro_f1"])["model"],
        "target_thresholds": {n: round(t, 2) for n, (_, t) in b_models.items()},
        "type_best": max(m_rows, key=lambda r: r["macro_f1"])["model"],
        "type_classes": classes,
        "excluded_classes": excluded,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
    }
    (MODELS_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics.drop(columns="params"))
    print("Найкращі моделі:", meta["target_best"], "/", meta["type_best"])
    return metrics


if __name__ == "__main__":
    main()

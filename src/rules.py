# Асоціативні правила: показники ділимо на діапазони, далі Apriori
# і залишаємо правила виду {діапазони показників} -> відмова.
import inspect
import json

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

from .data import (FAILURE_TYPE, FAILURE_UA, FEATURE_NAMES_UA, MODELS_DIR, NO_FAILURE, REPORTS_DIR,
                   TARGET, load_dataset)

BIN_FEATURES = ["air_temp", "process_temp", "speed", "torque", "tool_wear", "power", "temp_diff",
                "strain"]
# крайні діапазони роблю вузькими (по 5%), бо відмови в основному там
QUANTILES = [0.05, 0.25, 0.75, 0.95]
LEVELS = ["дуже низький", "низький", "середній", "високий", "дуже високий"]
FAILURE_ITEM = "ВІДМОВА"

MIN_SUPPORT = 0.002
MIN_CONFIDENCE = 0.2
MAX_LEN = 4

BINS_PATH = MODELS_DIR / "rules_bins.json"
RULES_PATH = REPORTS_DIR / "rules.csv"


def fit_bins(df):
    return {f: df[f].quantile(QUANTILES).round(3).tolist() for f in BIN_FEATURES}


def level(value, edges):
    for i, e in enumerate(edges):
        if value <= e:
            return LEVELS[i]
    return LEVELS[-1]


def to_items(df, bins, with_labels=True):
    """Кожен рядок -> множина елементів типу 'Крутний момент: високий'."""
    rows = []
    for _, r in df.iterrows():
        items = {f"Тип виробу: {r['type']}"}
        items |= {f"{FEATURE_NAMES_UA[f]}: {level(r[f], bins[f])}" for f in BIN_FEATURES}
        if with_labels and r[TARGET] == 1:
            items.add(FAILURE_ITEM)
            if r[FAILURE_TYPE] != NO_FAILURE:
                items.add(FAILURE_UA[r[FAILURE_TYPE]])
        rows.append(items)
    return rows


def one_hot(transactions):
    cols = sorted(set().union(*transactions))
    return pd.DataFrame([[c in t for c in cols] for t in transactions], columns=cols)


def mine_rules(df, bins):
    onehot = one_hot(to_items(df, bins))
    freq = apriori(onehot, min_support=MIN_SUPPORT, use_colnames=True, max_len=MAX_LEN)

    # у нових версіях mlxtend треба передавати num_itemsets
    kwargs = {"metric": "confidence", "min_threshold": MIN_CONFIDENCE}
    if "num_itemsets" in inspect.signature(association_rules).parameters:
        kwargs["num_itemsets"] = len(onehot)
    rules = association_rules(freq, **kwargs)

    outcomes = {FAILURE_ITEM, *FAILURE_UA.values()}
    rules = rules[
        rules["consequents"].apply(lambda s: len(s) == 1 and next(iter(s)) in outcomes)
        & rules["antecedents"].apply(lambda s: not (s & outcomes))
        & (rules["lift"] > 1)
    ]
    out = pd.DataFrame({
        "antecedents": rules["antecedents"].apply(lambda s: " + ".join(sorted(s))),
        "consequent": rules["consequents"].apply(lambda s: next(iter(s))),
        "support": rules["support"].round(4),
        "confidence": rules["confidence"].round(3),
        "lift": rules["lift"].round(2),
        "n_items": rules["antecedents"].apply(len),
    })
    # спочатку сильніші, при однаковому lift - коротші
    return out.sort_values(["lift", "n_items"], ascending=[False, True]).reset_index(drop=True)


def match_rules(row_items, rules):
    """Правила, умова яких повністю виконується для поточного запису."""
    ok = rules["antecedents"].apply(lambda a: set(a.split(" + ")) <= row_items)
    return rules[ok]


def load_rules():
    bins = json.loads(BINS_PATH.read_text(encoding="utf-8"))
    rules = pd.read_csv(RULES_PATH, encoding="utf-8-sig")
    return bins, rules


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    df = load_dataset()
    bins = fit_bins(df)
    rules = mine_rules(df, bins)
    BINS_PATH.write_text(json.dumps(bins, ensure_ascii=False, indent=2), encoding="utf-8")
    rules.to_csv(RULES_PATH, index=False, encoding="utf-8-sig")
    print(f"Знайдено правил: {len(rules)}")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(rules.head(10).to_string())
    return rules


if __name__ == "__main__":
    main()

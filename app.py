# Панель підтримки технічного обслуговування. Запуск: streamlit run app.py
import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import db
from src.anomaly import AE_FEATURES, MODEL_PATH, Autoencoder
from src.data import (FAILURE_UA, FEATURE_NAMES_UA, MODELS_DIR, NO_FAILURE, RAW_FEATURES,
                      REPORTS_DIR, prepare_features)
from src.rules import FAILURE_ITEM, load_rules, match_rules, to_items

st.set_page_config(page_title="Підтримка ТО обладнання", layout="wide")

MODEL_NAMES = {"DecisionTree": "Дерево рішень", "MLP": "Нейромережа MLP"}
INPUT_COLUMNS = ["Type", "Air temperature [K]", "Process temperature [K]",
                 "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


@st.cache_resource
def load_artifacts():
    meta = json.loads((MODELS_DIR / "meta.json").read_text(encoding="utf-8"))
    target_models = {n: joblib.load(MODELS_DIR / f"target_{n.lower()}.joblib") for n in MODEL_NAMES}
    type_models = {n: joblib.load(MODELS_DIR / f"type_{n.lower()}.joblib") for n in MODEL_NAMES}
    ae = Autoencoder.load(MODEL_PATH)
    bins, rules = load_rules()
    return meta, target_models, type_models, ae, bins, rules


def risk_level(p, t):
    if p >= t:
        return "Високий"
    if p >= t / 2:
        return "Середній"
    return "Низький"


def analyze(df, target_name, type_name):
    X = df[meta["features"]]
    t = meta["target_thresholds"][target_name]
    proba = target_models[target_name].predict_proba(X)[:, 1]
    type_model = type_models[type_name]
    type_proba = type_model.predict_proba(X)
    err, anomalous = ae.predict(df)

    # який показник найгірше відновлюється автокодером
    Z = ae.scaler.transform(df[AE_FEATURES])
    contrib = (ae.model.predict(Z) - Z) ** 2
    worst = [FEATURE_NAMES_UA[AE_FEATURES[i]] for i in contrib.argmax(axis=1)]

    res = df.copy()
    res["Ймовірність відмови"] = proba.round(3)
    res["Ризик"] = [risk_level(p, t) for p in proba]
    res["Тип відмови (прогноз)"] = [FAILURE_UA[c] for c in type_model.classes_[type_proba.argmax(1)]]
    res["Помилка реконструкції"] = err.round(4)
    res["Аномалія"] = np.where(anomalous, "так", "ні")
    res["Найбільше відхилення"] = worst
    return res, type_proba


def priority_for(row):
    if row["Ризик"] == "Високий" and row["Аномалія"] == "так":
        return "Критичний"
    if row["Ризик"] == "Високий":
        return "Високий"
    if row["Ризик"] == "Середній" or row["Аномалія"] == "так":
        return "Середній"
    return "Низький"


try:
    meta, target_models, type_models, ae, bins, rules = load_artifacts()
except FileNotFoundError:
    st.error("Моделі не знайдено. Спочатку запустіть навчання: `python -m src.pipeline`")
    st.stop()

# ---------------- бічна панель
st.sidebar.header("Дані")
source = st.sidebar.radio("Джерело", ["Ручне введення", "Завантажити CSV"])

st.sidebar.header("Моделі")
target_name = st.sidebar.selectbox(
    "Ризик відмови", list(MODEL_NAMES), format_func=MODEL_NAMES.get,
    index=list(MODEL_NAMES).index(meta["target_best"]))
type_name = st.sidebar.selectbox(
    "Тип відмови", list(MODEL_NAMES), format_func=MODEL_NAMES.get,
    index=list(MODEL_NAMES).index(meta["type_best"]))
st.sidebar.caption(f"Поріг тривоги: {meta['target_thresholds'][target_name]:.2f}")

st.title("Підтримка технічного обслуговування обладнання")

if source == "Ручне введення":
    with st.form("manual"):
        c1, c2, c3 = st.columns(3)
        equipment = c1.text_input("Обладнання / інв. номер", "Верстат-01")
        ptype = c1.selectbox("Тип виробу", ["L", "M", "H"],
                             help="L - низька, M - середня, H - висока якість")
        air = c2.number_input("Температура повітря, K", 290.0, 310.0, 300.0, 0.1)
        proc = c2.number_input("Температура процесу, K", 300.0, 320.0, 310.0, 0.1)
        speed = c3.number_input("Швидкість обертання, об/хв", 1000, 3000, 1500, 10)
        torque = c3.number_input("Крутний момент, Н·м", 0.0, 100.0, 40.0, 0.5)
        wear = c1.number_input("Знос інструменту, хв", 0, 300, 100, 1)
        st.form_submit_button("Проаналізувати", type="primary")
    raw = pd.DataFrame([[ptype, air, proc, speed, torque, wear]], columns=INPUT_COLUMNS)
    data = prepare_features(raw)
    data.insert(0, "equipment", equipment)
else:
    st.sidebar.caption("CSV у форматі датасету: Type, Air temperature [K], Process temperature [K], "
                       "Rotational speed [rpm], Torque [Nm], Tool wear [min]")
    file = st.sidebar.file_uploader("CSV-файл", type="csv")
    if file is None:
        st.info("Завантажте CSV-файл у бічній панелі або перейдіть на ручне введення.")
        st.stop()
    try:
        raw = pd.read_csv(file, encoding="utf-8-sig")
        ids = raw["Product ID"].astype(str) if "Product ID" in raw else None
        data = prepare_features(raw)
    except Exception as e:  # некоректний файл
        st.error(f"Не вдалося прочитати файл: {e}")
        st.stop()
    data.insert(0, "equipment", ids.values[:len(data)] if ids is not None
                else [f"Запис {i + 1}" for i in range(len(data))])

results, type_proba = analyze(data, target_name, type_name)
type_classes = type_models[type_name].classes_

if len(results) > 1:
    sel = st.sidebar.selectbox(
        "Запис для детального аналізу", results.index,
        format_func=lambda i: f"{results.at[i, 'equipment']} ({results.at[i, 'Ризик'].lower()} ризик)")
else:
    sel = results.index[0]
current = results.loc[sel]

tab_pred, tab_anom, tab_rules, tab_tickets, tab_quality = st.tabs(
    ["Прогноз", "Аномалії", "Правила", "Заявки", "Якість моделей"])

# ---------------- прогноз
with tab_pred:
    if len(results) > 1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Записів", len(results))
        c2.metric("Високий ризик", int((results["Ризик"] == "Високий").sum()))
        c3.metric("Середній ризик", int((results["Ризик"] == "Середній").sum()))
        c4.metric("Аномалій", int((results["Аномалія"] == "так").sum()))
        show = ["equipment", "type"] + RAW_FEATURES + ["Ймовірність відмови", "Ризик",
                                                       "Тип відмови (прогноз)", "Аномалія"]
        only_risky = st.checkbox("Показати лише високий ризик або аномалії")
        view = results[show]
        if only_risky:
            view = view[(results["Ризик"] == "Високий") | (results["Аномалія"] == "так")]
        st.dataframe(view.sort_values("Ймовірність відмови", ascending=False),
                     width="stretch", hide_index=True)
        st.download_button("Завантажити результати (CSV)",
                           results.to_csv(index=False).encode("utf-8-sig"),
                           "prognoz.csv", "text/csv")
        st.divider()

    st.subheader(f"Обладнання: {current['equipment']}")
    c1, c2, c3 = st.columns(3)
    c1.metric("Ймовірність відмови", f"{current['Ймовірність відмови']:.1%}")
    c2.metric("Рівень ризику", current["Ризик"])
    c3.metric("Аномальний режим", current["Аномалія"])

    st.markdown("**Ймовірності типів відмови** (окрема модель, ризик на неї не впливає)")
    probs = pd.Series(type_proba[results.index.get_loc(sel)],
                      index=[FAILURE_UA[c] for c in type_classes]).sort_values(ascending=False)
    st.bar_chart(probs)
    if current["Ризик"] == "Високий":
        st.warning(f"Рекомендовано перевірку. Найімовірніша причина: {current['Тип відмови (прогноз)']}.")
    elif current["Тип відмови (прогноз)"] != FAILURE_UA[NO_FAILURE]:
        st.info(f"Модель типу відмови вказує на «{current['Тип відмови (прогноз)']}», "
                "але ризик відмови нижче порогу.")
    else:
        st.success("Режим у межах норми.")

# ---------------- аномалії
with tab_anom:
    st.markdown(
        f"Автокодер навчено лише на нормальних режимах. Якщо помилка реконструкції більша за "
        f"поріг **{ae.threshold:.3f}** ({ae.percentile}-й перцентиль), режим вважається аномальним.")
    c1, c2 = st.columns(2)
    c1.metric("Помилка реконструкції", f"{current['Помилка реконструкції']:.3f}",
              delta=f"{current['Помилка реконструкції'] - ae.threshold:+.3f} до порогу",
              delta_color="inverse")
    c2.metric("Найбільше відхилення", current["Найбільше відхилення"])
    if len(results) > 1:
        st.markdown("**Записи, відсортовані за помилкою реконструкції**")
        st.dataframe(results.sort_values("Помилка реконструкції", ascending=False)[
            ["equipment", "Помилка реконструкції", "Аномалія", "Найбільше відхилення", "Ризик"]],
            width="stretch", hide_index=True)

# ---------------- правила
with tab_rules:
    items = to_items(data.loc[[sel]], bins, with_labels=False)[0]
    matched = match_rules(items, rules)
    st.markdown(f"**Правила, що спрацювали для «{current['equipment']}»**")
    if matched.empty:
        st.success("Жодне правило відмови не спрацювало.")
    else:
        st.dataframe(matched.drop(columns="n_items").head(15), width="stretch",
                     hide_index=True)
    st.caption("Поточні діапазони показників: " + ", ".join(sorted(items)))

    st.divider()
    st.markdown("**Усі знайдені правила**")
    outcome = st.selectbox("Наслідок", ["Усі"] + sorted(rules["consequent"].unique()))
    min_conf = st.slider("Мінімальна достовірність (confidence)", 0.2, 1.0, 0.5, 0.05)
    view = rules[rules["confidence"] >= min_conf]
    if outcome != "Усі":
        view = view[view["consequent"] == outcome]
    st.dataframe(view.drop(columns="n_items"), width="stretch", hide_index=True)
    st.caption(f"«{FAILURE_ITEM}» - будь-яка відмова. support - частка записів з умовою і наслідком, "
               "confidence - частка відмов серед записів з умовою, lift - у скільки разів це частіше, "
               "ніж у середньому.")

# ---------------- заявки
with tab_tickets:
    st.subheader("Нова заявка на перевірку")
    with st.form("ticket", clear_on_submit=True):
        c1, c2 = st.columns(2)
        equipment = c1.text_input("Обладнання", current["equipment"])
        priority = c2.selectbox("Пріоритет", db.PRIORITIES,
                                index=db.PRIORITIES.index(priority_for(current)))
        author = c1.text_input("Хто створює")
        description = st.text_area(
            "Опис", f"Ризик відмови {current['Ймовірність відмови']:.1%} ({current['Ризик'].lower()}), "
                    f"ймовірний тип: {current['Тип відмови (прогноз)']}, "
                    f"аномалія: {current['Аномалія']}.")
        if st.form_submit_button("Створити заявку", type="primary"):
            if not equipment.strip():
                st.error("Вкажіть обладнання.")
            else:
                readings = {c: float(current[c]) for c in RAW_FEATURES}
                readings["type"] = current["type"]
                tid = db.add_ticket(equipment.strip(), priority, description, author.strip(),
                                    risk=float(current["Ймовірність відмови"]),
                                    failure_type=current["Тип відмови (прогноз)"],
                                    anomaly=current["Аномалія"] == "так", readings=readings)
                st.success(f"Заявку №{tid} створено.")

    st.subheader("Список заявок")
    status = st.selectbox("Статус", ["Усі"] + db.STATUSES)
    tickets = pd.DataFrame(db.list_tickets(None if status == "Усі" else status))
    if tickets.empty:
        st.caption("Заявок поки немає.")
    else:
        tickets["anomaly"] = tickets["anomaly"].map({1: "так", 0: "ні"})
        st.dataframe(
            tickets.drop(columns="readings").rename(columns={
                "id": "№", "created_at": "Створено", "equipment": "Обладнання",
                "priority": "Пріоритет", "risk": "Ризик", "failure_type": "Тип відмови",
                "anomaly": "Аномалія", "description": "Опис", "author": "Автор",
                "status": "Статус"}),
            width="stretch", hide_index=True)
        c1, c2, c3 = st.columns([1, 1, 1])
        tid = c1.selectbox("Заявка №", tickets["id"])
        new_status = c2.selectbox("Новий статус", db.STATUSES)
        c3.write("")
        if c3.button("Змінити статус"):
            db.set_status(int(tid), new_status)
            st.rerun()

# ---------------- якість моделей
with tab_quality:
    metrics = pd.read_csv(REPORTS_DIR / "metrics.csv", encoding="utf-8-sig")
    st.markdown("**Тестова вибірка** (20%, стратифікована, моделі її не бачили)")
    st.dataframe(metrics, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    for col, task, name in [(c1, "target", target_name), (c2, "type", type_name)]:
        cm = pd.read_csv(REPORTS_DIR / f"confusion_{task}_{name.lower()}.csv",
                         index_col=0, encoding="utf-8-sig")
        col.markdown(f"Матриця помилок: {'ризик' if task == 'target' else 'тип'} відмови, "
                     f"{MODEL_NAMES[name]}")
        col.dataframe(cm, width="stretch")
    st.markdown("**Детектор аномалій**")
    st.dataframe(pd.read_csv(REPORTS_DIR / "anomaly_metrics.csv", encoding="utf-8-sig"),
                 hide_index=True)

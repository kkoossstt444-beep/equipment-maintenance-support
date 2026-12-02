# Автокодер на MLPRegressor. Вчиться тільки на нормальних режимах (target = 0),
# аномалія - коли помилка відновлення більша за 99-й перцентиль на нормальних даних.
import joblib
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, MODELS_DIR, REPORTS_DIR, SEED, TARGET, load_dataset, split

AE_FEATURES = [f for f in FEATURES if f != "type_code"]
MODEL_PATH = MODELS_DIR / "anomaly.joblib"


class Autoencoder:
    def __init__(self, hidden=(8, 3, 8), percentile=99):
        self.percentile = percentile
        self.scaler = StandardScaler()
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation="tanh",
                                  alpha=1e-4, max_iter=1500, random_state=SEED)
        self.threshold = None

    def fit(self, normal_train, normal_calib):
        Z = self.scaler.fit_transform(normal_train[AE_FEATURES])
        self.model.fit(Z, Z)
        # поріг рахуємо на нормальних даних, яких модель не бачила
        self.threshold = float(np.percentile(self.errors(normal_calib), self.percentile))
        return self

    def errors(self, df):
        Z = self.scaler.transform(df[AE_FEATURES])
        return ((self.model.predict(Z) - Z) ** 2).mean(axis=1)

    def predict(self, df):
        err = self.errors(df)
        return err, err > self.threshold

    def save(self, path=MODEL_PATH):
        joblib.dump(self.__dict__, path)

    @classmethod
    def load(cls, path=MODEL_PATH):
        ae = cls()
        ae.__dict__.update(joblib.load(path))
        return ae


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_dataset()
    train_full, test = split(df)  # такий самий поділ, як у train.py
    normal = train_full[train_full[TARGET] == 0]
    normal_fit, normal_calib = split(normal)

    ae = Autoencoder().fit(normal_fit, normal_calib)
    ae.save()

    _, flag = ae.predict(test)
    y = test[TARGET].to_numpy()
    report = pd.DataFrame([{
        "threshold_mse": round(ae.threshold, 5),
        "percentile": ae.percentile,
        "anomaly_rate_normal": round(flag[y == 0].mean(), 4),
        "anomaly_rate_failures": round(flag[y == 1].mean(), 4),
        "n_normal": int((y == 0).sum()),
        "n_failures": int((y == 1).sum()),
    }])
    report.to_csv(REPORTS_DIR / "anomaly_metrics.csv", index=False, encoding="utf-8-sig")
    print(report.T.to_string(header=False))
    return report


if __name__ == "__main__":
    main()

# Запуск усього навчання однією командою: python -m src.pipeline
from . import anomaly, rules, train

if __name__ == "__main__":
    print("== Класифікатори ==")
    train.main()
    print("\n== Детектор аномалій ==")
    anomaly.main()
    print("\n== Асоціативні правила ==")
    rules.main()

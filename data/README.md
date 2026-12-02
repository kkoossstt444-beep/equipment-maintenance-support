# Дані

`ai4i2020.csv` — AI4I 2020 Predictive Maintenance Dataset (S. Matzka, 2020), UCI Machine Learning Repository,
https://archive.ics.uci.edu/dataset/601. Ліцензія CC BY 4.0.

Це першоджерело датасету Kaggle «Machine Predictive Maintenance Classification».
`src/data.py` приймає обидва формати: стовпці `Target`/`Failure Type` (Kaggle) або
`Machine failure` + прапорці TWF/HDF/PWF/OSF/RNF (UCI).

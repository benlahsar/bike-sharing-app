# Prévision de la demande horaire de vélos (Streamlit)

Application web légère réalisée avec **Streamlit** pour un exposé académique de Machine Learning, à partir du jeu de données **UCI Bike Sharing (`hour.csv`)** et de la configuration du projet source [`bike-sharing-ml`](../bike-sharing-ml).

## Structure du projet

```text
bike-sharing-app/
├── data/
│   ├── hour.csv          # Copie du dataset UCI Bike Sharing (non modifié)
│   └── Readme.txt        # Documentation officielle du dataset
├── models/               # Pipelines scikit-learn exportés (.joblib) + metadata.json
├── app.py                # Application Streamlit (interface en français)
├── train.py              # Script d'entraînement chronologique et d'export joblib
├── pyproject.toml        # Dépendances Python >= 3.11 gérées par uv
├── uv.lock               # Verrouillage exact des dépendances
└── README.md
```

## Méthodologie ML utilisée

- **Cible :** `cnt` (nombre total de locations par heure).
- **Prévention de la fuite de données :** exclusion de `casual`, `registered` (`cnt = casual + registered`), `instant` et `dteday`.
- **Variables catégorielles (`OneHotEncoder(handle_unknown="ignore")`) :** `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`.
- **Variables numériques (`StandardScaler`) :** `temp`, `atemp`, `hum`, `windspeed`.
- **Découpage chronologique (sans mélange aléatoire) :** tri par `instant`, puis séparation 60 % Train / 20 % Validation / 20 % Test.
- **Modèles entraînés strictement sur Train :** `LinearRegression`, `Ridge` et `Lasso` (hyperparamètre `alpha` sélectionné via `GridSearchCV` + `TimeSeriesSplit(n_splits=5)`), comparés à une baseline `DummyRegressor(strategy="mean")`.

## Commandes `uv` pour installer, entraîner et lancer l'application

### 1. Installer les dépendances

```bash
cd /home/nizar/Platform/bike-sharing-app
uv sync
```

### 2. Entraîner et exporter les modèles (`joblib`)

```bash
uv run python train.py
```

Les pipelines entraînés et leurs métriques sont enregistrés dans `models/`.

### 3. Lancer l'application Streamlit

```bash
uv run streamlit run app.py
```

L'application s'ouvre ensuite dans le navigateur (par défaut sur `http://localhost:8501`).

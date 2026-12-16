"""Application Streamlit pour l'exposé ML : prévision horaire de la demande de vélos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train import FEATURE_COLUMNS, MODEL_FILES, MODELS_DIR, train_and_export

st.set_page_config(
    page_title="Prévision de la demande de vélos",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_ORDER = ["LinearRegression", "Ridge", "Lasso"]
MODEL_LABELS = {
    "LinearRegression": "LinearRegression (meilleur modèle)",
    "Ridge": "Ridge (régularisation L2)",
    "Lasso": "Lasso (régularisation L1)",
}
ALL_MODEL_COLORS = {
    "LinearRegression": "#1f77b4",
    "Ridge": "#2ca02c",
    "Lasso": "#ff7f0e",
    "DummyRegressor": "#7f7f7f",
}

SEASON_LABELS = {
    1: "1 — Printemps",
    2: "2 — Été",
    3: "3 — Automne",
    4: "4 — Hiver",
}
MONTH_LABELS = {
    1: "1 — Janvier",
    2: "2 — Février",
    3: "3 — Mars",
    4: "4 — Avril",
    5: "5 — Mai",
    6: "6 — Juin",
    7: "7 — Juillet",
    8: "8 — Août",
    9: "9 — Septembre",
    10: "10 — Octobre",
    11: "11 — Novembre",
    12: "12 — Décembre",
}
WEEKDAY_LABELS = {
    0: "0 — Dimanche",
    1: "1 — Lundi",
    2: "2 — Mardi",
    3: "3 — Mercredi",
    4: "4 — Jeudi",
    5: "5 — Vendredi",
    6: "6 — Samedi",
}
WEATHER_LABELS = {
    1: "1 — Temps clair / peu nuageux",
    2: "2 — Brume / nuageux",
    3: "3 — Pluie légère / neige légère",
    4: "4 — Pluie forte / orage / brouillard",
}


@st.cache_resource(show_spinner="Chargement des modèles entraînés...")
def load_artifacts(models_dir: Path = MODELS_DIR) -> tuple[dict[str, Any], dict[str, Any]]:
    """Charge les pipelines joblib et les métadonnées (entraîne si absent)."""
    metadata_path = models_dir / "metadata.json"
    required_files = [models_dir / MODEL_FILES[name] for name in MODEL_FILES]

    if not metadata_path.exists() or any(not p.exists() for p in required_files):
        train_and_export(models_dir=models_dir)

    pipelines = {
        name: joblib.load(models_dir / filename)
        for name, filename in MODEL_FILES.items()
    }
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return pipelines, metadata


def clamp_prediction(value: float) -> float:
    """Borne une prédiction de comptage à >= 0."""
    return float(max(0.0, value))


def build_input_frame(
    *,
    season: int,
    yr: int,
    mnth: int,
    hr: int,
    holiday: int,
    weekday: int,
    workingday: int,
    weathersit: int,
    temp_norm: float,
    atemp_norm: float,
    hum_norm: float,
    windspeed_norm: float,
) -> pd.DataFrame:
    """Construit un DataFrame d'entrée aligné sur les colonnes du Pipeline."""
    row = {
        "season": season,
        "yr": yr,
        "mnth": mnth,
        "hr": hr,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weathersit,
        "temp": temp_norm,
        "atemp": atemp_norm,
        "hum": hum_norm,
        "windspeed": windspeed_norm,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def build_hourly_profile(
    base_row: pd.DataFrame,
    pipelines: dict[str, Any],
) -> pd.DataFrame:
    """Calcule la demande prédite sur les 24 heures de la journée pour les 3 modèles."""
    hours = list(range(24))
    hourly_df = pd.concat([base_row] * 24, ignore_index=True)
    hourly_df["hr"] = hours

    records: list[dict[str, Any]] = []
    for model_name in MODEL_ORDER:
        raw_preds = pipelines[model_name].predict(hourly_df)
        for hour, raw_pred in zip(hours, raw_preds):
            records.append(
                {
                    "Heure": hour,
                    "Heure_str": f"{hour:02d}h00",
                    "Modèle": model_name,
                    "Demande prédite": round(clamp_prediction(float(raw_pred)), 1),
                }
            )
    return pd.DataFrame(records)


def render_sidebar() -> tuple[str, dict[str, Any]]:
    """Affiche les contrôles interactifs dans la barre latérale et retourne les choix."""
    st.sidebar.header("⚙️ Paramètres de simulation")

    active_model = st.sidebar.selectbox(
        "Modèle principal",
        options=MODEL_ORDER,
        index=0,
        format_func=lambda m: MODEL_LABELS[m],
        help="Permet de basculer entre la régression linéaire simple et ses variantes régularisées.",
    )

    st.sidebar.subheader("📅 Contexte temporel")
    yr = st.sidebar.radio(
        "Année",
        options=[0, 1],
        index=1,
        format_func=lambda y: "2011 (yr = 0)" if y == 0 else "2012 (yr = 1)",
        horizontal=True,
    )
    season = st.sidebar.selectbox(
        "Saison",
        options=list(SEASON_LABELS.keys()),
        index=1,
        format_func=lambda s: SEASON_LABELS[s],
    )
    mnth = st.sidebar.selectbox(
        "Mois",
        options=list(MONTH_LABELS.keys()),
        index=5,
        format_func=lambda m: MONTH_LABELS[m],
    )
    hr = st.sidebar.slider(
        "Heure de la journée",
        min_value=0,
        max_value=23,
        value=17,
        format="%02dh",
    )
    weekday = st.sidebar.selectbox(
        "Jour de la semaine",
        options=list(WEEKDAY_LABELS.keys()),
        index=2,
        format_func=lambda d: WEEKDAY_LABELS[d],
    )

    col_hol, col_work = st.sidebar.columns(2)
    with col_hol:
        holiday = int(
            st.checkbox(
                "Jour férié",
                value=False,
                help="Cochez si la journée est un jour férié officiel.",
            )
        )
    with col_work:
        default_work = (weekday not in (0, 6)) and (holiday == 0)
        workingday = int(
            st.checkbox(
                "Jour ouvré",
                value=default_work,
                help="1 si ce n'est ni un week-end ni un jour férié.",
            )
        )

    st.sidebar.subheader("🌦️ Conditions météorologiques")
    weathersit = st.sidebar.selectbox(
        "Météo",
        options=list(WEATHER_LABELS.keys()),
        index=0,
        format_func=lambda w: WEATHER_LABELS[w],
    )
    temp_c = st.sidebar.slider(
        "Température réelle (°C)",
        min_value=0.0,
        max_value=41.0,
        value=22.0,
        step=0.5,
        help="Normalisée dans le dataset par division par 41 °C.",
    )
    sync_atemp = st.sidebar.checkbox(
        "Aligner la température ressentie sur la température réelle",
        value=True,
        help="Dans hour.csv, temp et atemp ont une corrélation de 0,992.",
    )
    if sync_atemp:
        atemp_c = temp_c
    else:
        atemp_c = st.sidebar.slider(
            "Température ressentie (°C)",
            min_value=0.0,
            max_value=50.0,
            value=min(50.0, temp_c),
            step=0.5,
            help="Normalisée dans le dataset par division par 50 °C.",
        )

    hum_pct = st.sidebar.slider(
        "Humidité (%)",
        min_value=0,
        max_value=100,
        value=55,
        step=1,
    )
    wind_kmh = st.sidebar.slider(
        "Vitesse du vent (km/h)",
        min_value=0,
        max_value=67,
        value=12,
        step=1,
        help="Normalisée dans le dataset par division par 67 km/h.",
    )

    temp_norm = float(np.clip(temp_c / 41.0, 0.0, 1.0))
    atemp_norm = float(np.clip(atemp_c / 50.0, 0.0, 1.0))
    hum_norm = float(np.clip(hum_pct / 100.0, 0.0, 1.0))
    windspeed_norm = float(np.clip(wind_kmh / 67.0, 0.0, 1.0))

    with st.sidebar.expander("Valeurs normalisées transmises au modèle"):
        st.caption(
            f"`temp` = {temp_norm:.3f} · `atemp` = {atemp_norm:.3f} · "
            f"`hum` = {hum_norm:.2f} · `windspeed` = {windspeed_norm:.3f}"
        )

    inputs = {
        "season": season,
        "yr": yr,
        "mnth": mnth,
        "hr": hr,
        "holiday": holiday,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": weathersit,
        "temp_c": temp_c,
        "atemp_c": atemp_c,
        "hum_pct": hum_pct,
        "wind_kmh": wind_kmh,
        "temp_norm": temp_norm,
        "atemp_norm": atemp_norm,
        "hum_norm": hum_norm,
        "windspeed_norm": windspeed_norm,
    }
    return active_model, inputs


def render_prediction_tab(
    active_model: str,
    inputs: dict[str, Any],
    pipelines: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Affiche l'onglet principal de démonstration interactive."""
    input_df = build_input_frame(
        season=inputs["season"],
        yr=inputs["yr"],
        mnth=inputs["mnth"],
        hr=inputs["hr"],
        holiday=inputs["holiday"],
        weekday=inputs["weekday"],
        workingday=inputs["workingday"],
        weathersit=inputs["weathersit"],
        temp_norm=inputs["temp_norm"],
        atemp_norm=inputs["atemp_norm"],
        hum_norm=inputs["hum_norm"],
        windspeed_norm=inputs["windspeed_norm"],
    )

    raw_predictions = {
        name: float(pipelines[name].predict(input_df)[0])
        for name in MODEL_ORDER
    }
    clamped_predictions = {
        name: clamp_prediction(val) for name, val in raw_predictions.items()
    }
    train_mean = float(metadata["dataset"]["train_mean_cnt"])

    active_raw = raw_predictions[active_model]
    active_clamped = clamped_predictions[active_model]
    delta_vs_mean = active_clamped - train_mean

    year_text = "2012" if inputs["yr"] == 1 else "2011"
    day_type = "Jour férié" if inputs["holiday"] else ("Jour ouvré" if inputs["workingday"] else "Week-end / repos")
    st.info(
        f"**Scénario sélectionné :** {inputs['hr']:02d}h00 · "
        f"{WEEKDAY_LABELS[inputs['weekday']].split(' — ')[1]} ({day_type}) · "
        f"{MONTH_LABELS[inputs['mnth']].split(' — ')[1]} {year_text} · "
        f"{SEASON_LABELS[inputs['season']].split(' — ')[1]} · "
        f"{WEATHER_LABELS[inputs['weathersit']].split(' — ')[1]} · "
        f"{inputs['temp_c']:.1f} °C · {inputs['hum_pct']} % humidité · {inputs['wind_kmh']} km/h vent"
    )

    hero_col, detail_col = st.columns([1.2, 2.0])
    with hero_col:
        st.metric(
            label=f"Demande horaire prédite — {active_model}",
            value=f"{round(active_clamped):,} vélos / h".replace(",", " "),
            delta=f"{delta_vs_mean:+.0f} vs moyenne Train ({train_mean:.0f})",
        )
        if active_raw < 0:
            st.caption(
                f"Prédiction linéaire brute : {active_raw:.1f} → bornée à 0 "
                "(un nombre de locations ne peut pas être négatif)."
            )
        else:
            st.caption(f"Estimation continue exacte : {active_clamped:.1f} locations/heure.")

    with detail_col:
        st.markdown("##### Comparaison directe des 3 modèles")
        comp_cols = st.columns(3)
        for col, name in zip(comp_cols, MODEL_ORDER):
            val = clamped_predictions[name]
            diff_lr = val - clamped_predictions["LinearRegression"]
            delta_label = (
                "Référence"
                if name == "LinearRegression"
                else f"{diff_lr:+.1f} vs LinearRegression"
            )
            with col:
                st.metric(
                    label=name + (" ★" if name == active_model else ""),
                    value=f"{round(val):,} vélos".replace(",", " "),
                    delta=delta_label,
                    delta_color="off",
                )

    comparison_rows = []
    for name in MODEL_ORDER:
        raw_val = raw_predictions[name]
        clamped_val = clamped_predictions[name]
        comparison_rows.append(
            {
                "Modèle": name,
                "Sélectionné": "Oui" if name == active_model else "",
                "Prédiction brute": round(raw_val, 2),
                "Prédiction bornée (≥ 0)": round(clamped_val, 1),
                "Écart vs LinearRegression": round(
                    clamped_val - clamped_predictions["LinearRegression"], 2
                ),
                "Écart vs Baseline moyenne": round(clamped_val - train_mean, 1),
            }
        )
    st.dataframe(
        pd.DataFrame(comparison_rows),
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.subheader("📈 Profil horaire prédit sur 24 heures (00h – 23h)")
    st.caption(
        "À conditions calendaires et météorologiques constantes, le graphique montre "
        "l'évolution de la demande horaire estimée par les 3 modèles et la position de l'heure choisie."
    )

    hourly_df = build_hourly_profile(input_df, pipelines)
    selected_hour = inputs["hr"]

    line_chart = (
        alt.Chart(hourly_df)
        .mark_line(point=True)
        .encode(
            x=alt.X(
                "Heure:O",
                title="Heure de la journée",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y(
                "Demande prédite:Q",
                title="Locations horaires prédites (cnt)",
                scale=alt.Scale(zero=True),
            ),
            color=alt.Color(
                "Modèle:N",
                scale=alt.Scale(
                    domain=MODEL_ORDER,
                    range=[ALL_MODEL_COLORS[m] for m in MODEL_ORDER],
                ),
                legend=alt.Legend(orient="top", title="Modèle"),
            ),
            strokeWidth=alt.condition(
                alt.datum["Modèle"] == active_model,
                alt.value(3.5),
                alt.value(1.8),
            ),
            opacity=alt.condition(
                alt.datum["Modèle"] == active_model,
                alt.value(1.0),
                alt.value(0.55),
            ),
            tooltip=[
                alt.Tooltip("Heure_str:N", title="Heure"),
                alt.Tooltip("Modèle:N", title="Modèle"),
                alt.Tooltip("Demande prédite:Q", title="Locations prédites", format=".1f"),
            ],
        )
    )

    baseline_rule = (
        alt.Chart(pd.DataFrame({"y": [train_mean], "label": [f"Baseline moyenne ({train_mean:.0f})"]}))
        .mark_rule(strokeDash=[6, 4], color="#7f7f7f", strokeWidth=1.5)
        .encode(y="y:Q", tooltip=[alt.Tooltip("label:N", title="Référence")])
    )

    selected_rule = (
        alt.Chart(pd.DataFrame({"Heure": [selected_hour]}))
        .mark_rule(color="#d62728", strokeDash=[4, 4], strokeWidth=2)
        .encode(x=alt.X("Heure:O"))
    )

    selected_point = (
        alt.Chart(
            hourly_df[
                (hourly_df["Heure"] == selected_hour)
                & (hourly_df["Modèle"] == active_model)
            ]
        )
        .mark_circle(size=160, color="#d62728")
        .encode(
            x=alt.X("Heure:O"),
            y=alt.Y("Demande prédite:Q"),
            tooltip=[
                alt.Tooltip("Heure_str:N", title="Heure sélectionnée"),
                alt.Tooltip("Modèle:N", title="Modèle actif"),
                alt.Tooltip("Demande prédite:Q", title="Locations prédites", format=".1f"),
            ],
        )
    )

    combined_chart = (
        (line_chart + baseline_rule + selected_rule + selected_point)
        .properties(height=380)
        .interactive()
    )
    st.altair_chart(combined_chart, width="stretch")


def render_metrics_tab(metadata: dict[str, Any]) -> None:
    """Affiche l'onglet méthodologie, découpage chronologique et métriques pour l'examen."""
    st.subheader("1. Découpage chronologique (Train / Validation / Test)")
    st.write(
        "Les observations de `hour.csv` (17 379 heures en 2011–2012) sont ordonnées dans le temps. "
        "Pour éviter toute fuite temporelle du futur vers le passé, le jeu de données est trié par "
        "`instant` puis découpé chronologiquement sans mélange aléatoire (60 % / 20 % / 20 %)."
    )

    splits_df = pd.DataFrame(metadata["splits"]).rename(
        columns={
            "split": "Sous-ensemble",
            "rows": "Observations",
            "ratio": "Part",
            "start_date": "Date de début",
            "end_date": "Date de fin",
            "mean_cnt": "Moyenne cnt",
        }
    )
    splits_df["Moyenne cnt"] = splits_df["Moyenne cnt"].round(2)
    st.dataframe(splits_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("2. Évaluation des modèles vs Baseline (`DummyRegressor`)")
    st.caption(
        "Tous les pipelines (`ColumnTransformer` + régresseur) et la baseline `DummyRegressor(strategy='mean')` "
        "sont ajustés strictement sur l'ensemble d'entraînement (`Train`)."
    )

    split_choice = st.radio(
        "Jeu d'évaluation affiché",
        options=["test", "validation"],
        index=0,
        format_func=lambda k: (
            "Test final (20 % — 3 476 observations)"
            if k == "test"
            else "Validation (20 % — 3 476 observations)"
        ),
        horizontal=True,
    )

    metrics_dict = metadata["metrics"][split_choice]
    metrics_rows = []
    for name in ["LinearRegression", "Ridge", "Lasso", "DummyRegressor"]:
        m = metrics_dict[name]
        metrics_rows.append(
            {
                "Modèle": name,
                "MAE (vélos)": round(m["MAE"], 2),
                "MSE": round(m["MSE"], 2),
                "RMSE (vélos)": round(m["RMSE"], 2),
                "R²": round(m["R2"], 4),
            }
        )
    metrics_df = pd.DataFrame(metrics_rows)
    st.dataframe(metrics_df, width="stretch", hide_index=True)

    metric_to_plot = st.selectbox(
        "Métrique à visualiser",
        options=["MAE (vélos)", "RMSE (vélos)", "R²"],
        index=0,
    )
    bar_chart = (
        alt.Chart(metrics_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Modèle:N", sort=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{metric_to_plot}:Q"),
            color=alt.Color(
                "Modèle:N",
                scale=alt.Scale(
                    domain=["LinearRegression", "Ridge", "Lasso", "DummyRegressor"],
                    range=[
                        ALL_MODEL_COLORS["LinearRegression"],
                        ALL_MODEL_COLORS["Ridge"],
                        ALL_MODEL_COLORS["Lasso"],
                        ALL_MODEL_COLORS["DummyRegressor"],
                    ],
                ),
                legend=None,
            ),
            tooltip=["Modèle:N", alt.Tooltip(f"{metric_to_plot}:Q", format=".3f")],
        )
        .properties(height=300)
    )
    st.altair_chart(bar_chart, width="stretch")

    st.divider()
    col_leak, col_hyper = st.columns(2)

    with col_leak:
        st.subheader("3. Prévention de la fuite de données")
        st.markdown(
            """
- **Fuite directe sur la cible (`cnt`) :** dans le dataset UCI, la variable cible est exactement égale à :
  `cnt = casual + registered`.
  Inclure `casual` ou `registered` dans les variables explicatives permettrait au modèle de reconstruire `cnt` artificiellement.
- **Identifiants exclus :** `instant` (index temporel) et `dteday` (date brute) sont également exclus des entrées (`X`).
- **Prétraitement sans fuite :** le `ColumnTransformer` applique `OneHotEncoder(handle_unknown="ignore")` aux 8 variables catégorielles (`season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday`, `weathersit`) et `StandardScaler` aux 4 variables numériques (`temp`, `atemp`, `hum`, `windspeed`), en étant ajusté **uniquement sur `Train`**.
- **Colinéarité mesurée sur `Train` :** `corr(temp, atemp) = {:.3f}`.
            """.format(
                metadata["dataset"]["temp_atemp_corr_train"]
            )
        )

    with col_hyper:
        st.subheader("4. Hyperparamètres (`alpha`) & Régularisation")
        hp = metadata["hyperparameters"]
        st.markdown(
            f"""
- **Ridge (L2) et Lasso (L1) :** l'hyperparamètre `alpha` contrôle l'intensité de la pénalisation des coefficients pour limiter le surapprentissage ou la colinéarité.
- **Sélection chronologique :** recherche sur la grille `{hp['alpha_grid']}` par `GridSearchCV` avec `{hp['cv']}` (critère : `MAE`) exclusivement sur `Train`.
- **Meilleur `alpha` retenu :**
  - **Ridge :** `alpha = {hp['ridge_best_alpha']}` (MAE moyenne CV : `{hp['ridge_cv_mae']:.2f}`)
  - **Lasso :** `alpha = {hp['lasso_best_alpha']}` (MAE moyenne CV : `{hp['lasso_cv_mae']:.2f}`, `max_iter = {hp['lasso_max_iter']}`)
- **Conclusion :** une régularisation très faible (`0.01`) est retenue et `LinearRegression` reste le modèle le plus simple avec des performances équivalentes ou légèrement meilleures.
            """
        )

    st.divider()
    st.subheader("5. Variables les plus influentes (`LinearRegression`)")
    st.caption(
        f"Ordonnée à l'origine (intercept) : `{metadata['linear_intercept']:.2f}` locations. "
        "Ci-dessous les 12 plus grands coefficients en valeur absolue."
    )
    coef_df = pd.DataFrame(metadata["top_coefficients"]).rename(
        columns={
            "feature": "Variable transformée",
            "coefficient": "Coefficient",
            "abs_coefficient": "Valeur absolue",
        }
    )
    coef_df["Coefficient"] = coef_df["Coefficient"].round(2)
    coef_df["Valeur absolue"] = coef_df["Valeur absolue"].round(2)
    st.dataframe(coef_df, width="stretch", hide_index=True)


def main() -> None:
    """Point d'entrée de l'application Streamlit."""
    pipelines, metadata = load_artifacts()

    st.title("🚲 Prévision de la demande horaire de vélos")
    st.caption(
        "Exposé Machine Learning · UCI Bike Sharing Dataset (`hour.csv`) · "
        "Pipeline scikit-learn (LinearRegression, Ridge, Lasso)"
    )

    active_model, inputs = render_sidebar()

    tab_demo, tab_metrics = st.tabs(
        ["🔮 Prédiction interactive", "📊 Modèles & Métriques"]
    )
    with tab_demo:
        render_prediction_tab(active_model, inputs, pipelines, metadata)
    with tab_metrics:
        render_metrics_tab(metadata)


if __name__ == "__main__":
    main()

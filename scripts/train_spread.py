
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    ConfusionMatrixDisplay
)

DATA_PATH = "data/processed/spread_data.csv"
MODEL_DIR = Path("models")
METRICS_DIR = Path("outputs/metrics")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [1, 3, 6]

FEATURES = [
    # GOFER
    "distance_to_fire",

    # ERA5-Land
    "temperature",
    "humidity",
    "wind_speed",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "precipitation",
    "soil_moisture",

    # NASADEM
    "elevation",
    "slope",
    "aspect",

    # MODIS
    "ndvi",
    "evi"
]

# Chargement du dataset
df = pd.read_csv(DATA_PATH)

TARGETS = [f"burned_{h}h" for h in HORIZONS]

# Vérifier les colonnes
required = FEATURES + TARGETS + ["fire_id"]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"Colonnes manquantes : {missing}")

# Nettoyage
df = df.dropna(subset=required).reset_index(drop=True)

print("Nombre de lignes :", len(df))
print("Nombre d'incendies :", df["fire_id"].nunique())

if df["fire_id"].nunique() < 2:
    raise ValueError(
        "Il faut plusieurs incendies pour "
        "séparer l'entraînement et le test."
    )

X = df[FEATURES]

# Séparation par incendie
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, groups=df["fire_id"])
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

print("Train :", len(X_train))
print("Test :", len(X_test))

metrics = []

for horizon in HORIZONS:

    target = f"burned_{horizon}h"

    print(f"\n===== Random Forest +{horizon}h =====")

    y_train = df[target].iloc[train_idx]
    y_test = df[target].iloc[test_idx]

    if set(y_train.unique()) != {0, 1}:
        print("Classes d'entraînement invalides.")
        continue

    print("Distribution des classes :")
    print(y_train.value_counts())

    # Initialisation du Random Forest
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    # Entraînement
    model.fit(X_train, y_train)

    # Prédictions
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # Évaluation
    has_both_classes = y_test.nunique() == 2

    scores = {
        "horizon": horizon,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": (
            roc_auc_score(y_test, y_proba)
            if has_both_classes else None
        ),
        "average_precision": (
            average_precision_score(y_test, y_proba)
            if has_both_classes else None
        ),
        "brier_score": brier_score_loss(
            y_test, y_proba
        )
    }

    metrics.append(scores)

    print(pd.Series(scores))

    # Sauvegarde du modèle
    joblib.dump(
        model,
        MODEL_DIR / f"rf_spread_{horizon}h.pkl"
    )

    # Matrice de confusion
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=[0, 1],
        display_labels=["Not burned", "Burned"],
        cmap="Blues"
    )

    plt.title(f"Random Forest +{horizon}h")

    plt.savefig(
        METRICS_DIR / f"confusion_{horizon}h.png",
        bbox_inches="tight"
    )

    plt.close()

    # Importance des variables
    importance = pd.Series(
        model.feature_importances_,
        index=FEATURES
    ).sort_values()

    importance.plot(kind="barh")

    plt.title(f"Feature importance +{horizon}h")
    plt.tight_layout()

    plt.savefig(
        METRICS_DIR / f"importance_{horizon}h.png"
    )

    plt.close()

# Sauvegarde des métriques
results = pd.DataFrame(metrics)

results.to_csv(
    METRICS_DIR / "rf_metrics.csv",
    index=False
)

print("\n===== FINAL RESULTS =====")
print(results.to_string(index=False))

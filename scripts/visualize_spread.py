
from pathlib import Path

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit

HORIZON = 6

# Charger le modèle et les données
model = joblib.load(
    f"models/rf_spread_{HORIZON}h.pkl"
)

df = pd.read_csv(
    "data/processed/spread_data.csv"
)

features = list(model.feature_names_in_)
targets = ["burned_1h", "burned_3h", "burned_6h"]

# Même nettoyage que pendant l'entraînement
df = df.dropna(
    subset=features + targets + ["fire_id"]
).reset_index(drop=True)

# Retrouver la séparation train/test
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

_, test_idx = next(
    splitter.split(
        df[features],
        groups=df["fire_id"]
    )
)

test = df.iloc[test_idx].copy()

# Choisir un incendie de test
fire_id = test["fire_id"].iloc[0]

fire = test[
    test["fire_id"] == fire_id
].copy()

# Choisir un instant d'observation
timestamp = sorted(fire["timestamp"].unique())[0]

fire = fire[
    fire["timestamp"] == timestamp
].copy()

# Calculer les probabilités
fire["probability"] = model.predict_proba(
    fire[features]
)[:, 1]

target = f"burned_{HORIZON}h"

print("Incendie :", fire_id)
print("Date :", timestamp)
print("Nombre de cellules :", len(fire))

# Générer les cartes
fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 7),
    sharex=True,
    sharey=True
)

# Propagation réelle
axes[0].scatter(
    fire["longitude"],
    fire["latitude"],
    c=fire[target],
    cmap="RdYlGn_r",
    vmin=0,
    vmax=1,
    marker="s",
    s=30
)

axes[0].set_title("Actual fire spread")

# Propagation prédite
scatter = axes[1].scatter(
    fire["longitude"],
    fire["latitude"],
    c=fire["probability"],
    cmap="RdYlGn_r",
    vmin=0,
    vmax=1,
    marker="s",
    s=30
)

axes[1].set_title(
    f"Predicted fire spread +{HORIZON}h"
)

for ax in axes:
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

fig.colorbar(
    scatter,
    ax=axes,
    label="Spread probability"
)

fig.suptitle(f"{fire_id} - {timestamp}")

# Sauvegarde
output = Path("outputs/maps")
output.mkdir(parents=True, exist_ok=True)

fig.savefig(
    output / f"prediction_{HORIZON}h.png",
    dpi=150,
    bbox_inches="tight"
)

fire.to_csv(
    output / f"prediction_{HORIZON}h.csv",
    index=False
)

plt.show()

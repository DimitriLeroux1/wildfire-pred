
from pathlib import Path

import ee
import pandas as pd

PROJECT_ID = "modular-decoder-422209-h6"

INPUT_PATH = Path("data/processed/gofer_cells.csv")
OUTPUT_PATH = Path("data/processed/terrain_data.csv")

BATCH_SIZE = 1000

TERRAIN_COLUMNS = [
    "elevation",
    "slope",
    "aspect"
]

# Initialisation de Google Earth Engine
ee.Initialize(project=PROJECT_ID)

# Chargement du modèle numérique de terrain
dem = ee.Image(
    "NASA/NASADEM_HGT/001"
).select("elevation")

# Calcul de la pente et de son orientation
terrain = ee.Terrain.products(dem).select(
    TERRAIN_COLUMNS
)

# Chargement des cellules GOFER
df = pd.read_csv(INPUT_PATH)

# Une seule extraction par cellule géographique
cells = df[
    ["cell_id", "latitude", "longitude"]
].drop_duplicates().reset_index(drop=True)

if cells["cell_id"].duplicated().any():
    raise ValueError(
        "Plusieurs coordonnées pour un même cell_id."
    )

print("Nombre total de lignes GOFER :", len(df))
print("Nombre de cellules uniques :", len(cells))

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Reprendre le traitement si un fichier existe
if OUTPUT_PATH.exists():
    existing = pd.read_csv(
        OUTPUT_PATH,
        dtype={"cell_id": str}
    )

    processed_ids = set(existing["cell_id"])

    cells = cells[
        ~cells["cell_id"].astype(str).isin(
            processed_ids
        )
    ].reset_index(drop=True)

    print(
        "Cellules déjà traitées :",
        len(processed_ids)
    )

total = len(cells)

print("Cellules restantes :", total)

# Extraction par lots
for start in range(0, total, BATCH_SIZE):

    batch = cells.iloc[
        start:start + BATCH_SIZE
    ]

    features = []

    for row in batch.itertuples():

        point = ee.Geometry.Point([
            float(row.longitude),
            float(row.latitude)
        ])

        feature = ee.Feature(
            point,
            {"cell_id": str(row.cell_id)}
        )

        features.append(feature)

    points = ee.FeatureCollection(features)

    # Extraction des données topographiques
    sampled = terrain.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first(),
        scale=30,
        crs=dem.projection(),
        tileScale=4
    )

    result = ee.data.computeFeatures({
        "expression": sampled,
        "fileFormat": "PANDAS_DATAFRAME"
    })

    result = result.reindex(
        columns=["cell_id"] + TERRAIN_COLUMNS
    )

    # Sauvegarde progressive
    result.to_csv(
        OUTPUT_PATH,
        mode="a",
        header=not OUTPUT_PATH.exists(),
        index=False
    )

    print(
        f"Progression : "
        f"{min(start + BATCH_SIZE, total)}/{total}"
    )

print("\n===== EXTRACTION TERMINÉE =====")

terrain_df = pd.read_csv(OUTPUT_PATH)

print(terrain_df.head())
print("\nDimensions :", terrain_df.shape)
print("\nValeurs manquantes :")
print(terrain_df.isna().sum())

print("\nFichier généré :", OUTPUT_PATH)

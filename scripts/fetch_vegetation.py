
from pathlib import Path
from bisect import bisect_right

import ee
import pandas as pd

PROJECT_ID = "modular-decoder-422209-h6"

INPUT_PATH = Path("data/processed/gofer_cells.csv")
OUTPUT_PATH = Path("data/processed/vegetation_data.csv")

BATCH_SIZE = 1000
COMPOSITE_DAYS = 16

VEGETATION_COLUMNS = ["ndvi", "evi"]

# Initialisation de Google Earth Engine
ee.Initialize(project=PROJECT_ID)

# Chargement des cellules GOFER
df = pd.read_csv(INPUT_PATH)

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

cells = df[
    ["cell_id", "latitude", "longitude", "timestamp"]
].drop_duplicates().reset_index(drop=True)

# Chargement du dataset MODIS
collection = ee.ImageCollection(
    "MODIS/061/MOD13Q1"
)

# Limiter la collection aux dates utiles
start_date = (
    cells["timestamp"].min()
    - pd.Timedelta(days=60)
)

end_date = (
    cells["timestamp"].max()
    + pd.Timedelta(days=1)
)

collection = collection.filterDate(
    start_date.isoformat(),
    end_date.isoformat()
)

# Récupérer les dates disponibles
available_dates = sorted(
    pd.to_datetime(
        collection.aggregate_array(
            "system:time_start"
        ).getInfo(),
        unit="ms",
        utc=True
    )
)

if not available_dates:
    raise RuntimeError("Aucune image MODIS disponible.")

print("Images MODIS disponibles :", len(available_dates))


# Sélectionner la dernière période terminée
# avant l'instant de prédiction
def find_modis_date(timestamp):

    cutoff = timestamp - pd.Timedelta(
        days=COMPOSITE_DAYS
    )

    index = bisect_right(
        available_dates,
        cutoff
    ) - 1

    if index < 0:
        return pd.NaT

    return available_dates[index]


cells["modis_date"] = cells["timestamp"].map(
    find_modis_date
)

# Une seule extraction par cellule et image MODIS
unique_cells = cells.dropna(
    subset=["modis_date"]
)[[
    "cell_id",
    "latitude",
    "longitude",
    "modis_date"
]].drop_duplicates().reset_index(drop=True)

if unique_cells.empty:
    raise RuntimeError("Aucune cellule MODIS exploitable.")

print("Nombre total de lignes GOFER :", len(df))
print("Extractions uniques :", len(unique_cells))

results = []
processed = 0

# Regrouper les cellules par image satellite
for modis_date, group in unique_cells.groupby("modis_date"):

    print(f"\nImage MODIS : {modis_date}")

    # Récupérer l'image correspondant à la date
    image = ee.Image(
        collection.filterDate(
            modis_date.isoformat(),
            (
                modis_date + pd.Timedelta(days=1)
            ).isoformat()
        ).first()
    )

    # Conserver uniquement les pixels de bonne qualité
    quality = image.select("SummaryQA").eq(0)

    # Convertir les valeurs NDVI et EVI
    vegetation = (
        image.select(["NDVI", "EVI"])
        .updateMask(quality)
        .multiply(0.0001)
        .rename(VEGETATION_COLUMNS)
    )

    # Extraire les données par lots
    for start in range(0, len(group), BATCH_SIZE):

        batch = group.iloc[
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

        # Extraction des pixels MODIS
        sampled = vegetation.reduceRegions(
            collection=points,
            reducer=ee.Reducer.first(),
            scale=250,
            crs=image.select("NDVI").projection(),
            tileScale=4
        )

        result = ee.data.computeFeatures({
            "expression": sampled,
            "fileFormat": "PANDAS_DATAFRAME"
        })

        result = result.reindex(
            columns=["cell_id", "ndvi", "evi"]
        )

        result["modis_date"] = modis_date

        results.append(result)

        processed += len(batch)

        print(
            f"Progression : "
            f"{processed}/{len(unique_cells)}"
        )


if not results:
    raise RuntimeError("Aucune donnée MODIS récupérée.")

vegetation_df = pd.concat(
    results,
    ignore_index=True
)

# Vérifier les valeurs récupérées
for column in VEGETATION_COLUMNS:

    vegetation_df[column] = pd.to_numeric(
        vegetation_df[column],
        errors="coerce"
    )

    vegetation_df[column] = (
        vegetation_df[column].where(
            vegetation_df[column].between(-0.2, 1)
        )
    )

# Associer les données MODIS aux observations GOFER
output = cells.merge(
    vegetation_df,
    on=["cell_id", "modis_date"],
    how="left",
    validate="many_to_one"
)

output = output[[
    "cell_id",
    "timestamp",
    "modis_date",
    "ndvi",
    "evi"
]]

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

output.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n===== EXTRACTION TERMINÉE =====")
print(output.head())

print("\nDimensions :", output.shape)

print("\nValeurs manquantes :")
print(output.isna().sum())

print("\nStatistiques :")
print(output[VEGETATION_COLUMNS].describe())

print("\nFichier généré :", OUTPUT_PATH)

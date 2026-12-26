
import pandas as pd

# Chargement des datasets
gofer = pd.read_csv(
    "data/processed/gofer_cells.csv"
)

weather = pd.read_csv(
    "data/processed/era5_weather.csv"
)

terrain = pd.read_csv(
    "data/processed/terrain_data.csv"
)

vegetation = pd.read_csv(
    "data/processed/vegetation_data.csv"
)

# Harmonisation des dates
gofer["timestamp"] = pd.to_datetime(
    gofer["timestamp"],
    utc=True
)

vegetation["timestamp"] = pd.to_datetime(
    vegetation["timestamp"],
    utc=True
)

# Fusion GOFER + ERA5
gofer["row_id"] = gofer.index

df = gofer.merge(
    weather,
    on="row_id",
    how="left",
    validate="one_to_one"
)

# Fusion avec NASADEM
df = df.merge(
    terrain,
    on="cell_id",
    how="left",
    validate="many_to_one"
)

# Fusion avec MODIS
df = df.merge(
    vegetation,
    on=["cell_id", "timestamp"],
    how="left",
    validate="many_to_one"
)

# Vérifications
assert len(df) == len(gofer)

print("Dimensions :", df.shape)

print("\nColonnes :")
print(df.columns.tolist())

print("\nValeurs manquantes :")
print(df.isna().sum())

print("\nStatistiques environnementales :")

print(df[[
    "temperature",
    "humidity",
    "wind_speed",
    "elevation",
    "slope",
    "aspect",
    "ndvi",
    "evi"
]].describe())

# Sauvegarde
df.to_csv(
    "data/processed/spread_data.csv",
    index=False
)

print("\nDataset final généré.")

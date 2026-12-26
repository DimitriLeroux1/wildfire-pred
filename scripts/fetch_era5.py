
import ee
import pandas as pd
import numpy as np

ee.Initialize(project="modular-decoder-422209-h6")

BANDS = [
    "temperature_2m",
    "dewpoint_temperature_2m",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "total_precipitation_hourly",
    "volumetric_soil_water_layer_1"
]

dataset = ee.ImageCollection(
    "ECMWF/ERA5_LAND/HOURLY"
).select(BANDS)

df = pd.read_csv("data/processed/gofer_cells.csv")

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    utc=True
)

df["era5_hour"] = df["timestamp"].dt.floor("h")
df["row_id"] = df.index

results = []

# Une opération par heure
for hour, group in df.groupby("era5_hour"):

    print("Récupération ERA5 :", hour)

    start = hour.isoformat()
    end = (hour + pd.Timedelta(hours=1)).isoformat()

    collection = dataset.filterDate(start, end)

    if collection.size().getInfo() == 0:
        print("Données météo indisponibles")
        continue

    image = ee.Image(collection.first())

    features = []

    for row in group.itertuples():

        point = ee.Geometry.Point([
            row.longitude,
            row.latitude
        ])

        feature = ee.Feature(
            point,
            {"row_id": int(row.row_id)}
        )

        features.append(feature)

    points = ee.FeatureCollection(features)

    # Extraction météo aux coordonnées des cellules
    sampled = image.reduceRegions(
        collection=points,
        reducer=ee.Reducer.first()
    )

    weather = ee.data.computeFeatures({
        "expression": sampled,
        "fileFormat": "PANDAS_DATAFRAME"
    })

    results.append(weather)

if not results:
    raise RuntimeError("Aucune donnée météo récupérée.")

weather = pd.concat(results, ignore_index=True)

# Conversion Kelvin -> Celsius
weather["temperature"] = (
    weather["temperature_2m"] - 273.15
)

weather["dewpoint"] = (
    weather["dewpoint_temperature_2m"] - 273.15
)

# Calcul de l'humidité relative (%)
t = weather["temperature"]
td = weather["dewpoint"]

weather["humidity"] = (
    100 * np.exp(
        (17.625 * td) / (243.04 + td)
        - (17.625 * t) / (243.04 + t)
    )
).clip(0, 100)

# Calcul du vent
u = weather["u_component_of_wind_10m"]
v = weather["v_component_of_wind_10m"]

weather["wind_speed"] = np.sqrt(u**2 + v**2) * 3.6

# Direction météorologique : provenance du vent
weather["wind_direction"] = (
    180 + np.degrees(np.arctan2(u, v))
) % 360

# Précipitations en millimètres
weather["precipitation"] = (
    weather["total_precipitation_hourly"] * 1000
).clip(lower=0)

weather["soil_moisture"] = (
    weather["volumetric_soil_water_layer_1"]
)

# Fusion avec les lignes GOFER
weather["row_id"] = weather["row_id"].astype(int)

columns = [
    "row_id",
    "temperature",
    "humidity",
    "wind_speed",
    "wind_direction",
    "precipitation",
    "soil_moisture",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m"
]

df[["row_id", "era5_hour"]].merge(
    weather[columns],
    on="row_id",
    how="left",
    validate="one_to_one"
).to_csv(
    "data/processed/era5_weather.csv",
    index=False
)

print(weather[columns].head())
print("Nombre de lignes météo :", len(weather))

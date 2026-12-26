
from pathlib import Path

import geopandas as gpd
import pandas as pd
import numpy as np
from shapely.geometry import Point

GRID_SIZE = 1000
BUFFER = 10000
HORIZONS = [1, 3, 6]

# None = traiter tous les incendies
MAX_FIRES = None

# None = traiter tous les instants disponibles
MAX_TIMESTEPS = 24

gdf = gpd.read_file(
    "data/gofer/GOFER_Combined/GOFERC_fireProg.shp"
)

gdf = gdf.to_crs("EPSG:3310")
gdf["geometry"] = gdf.geometry.make_valid()

gdf["timestamp"] = pd.to_datetime(
    gdf["tUTC"],
    utc=True,
    format="mixed"
)

rows = []

fires = gdf.groupby(["fname", "fyear"])

print("Nombre d'incendies disponibles :", fires.ngroups)

for index, ((fire_name, fire_year), fire) in enumerate(fires):

    if MAX_FIRES is not None and index >= MAX_FIRES:
        break

    fire_id = f"{fire_year}_{fire_name}"

    print(f"\nTraitement : {fire_id}")

    perimeters = {
        timestamp: group.geometry.union_all()
        for timestamp, group in fire.groupby("timestamp")
    }

    # Sélection des instants avec observations futures
    timestamps = [
        timestamp
        for timestamp in perimeters
        if not perimeters[timestamp].is_empty
        and all(
            timestamp + pd.Timedelta(hours=h) in perimeters
            for h in HORIZONS
        )
    ]

    # Répartir les observations sur la durée du feu
    if MAX_TIMESTEPS is not None:
        if len(timestamps) > MAX_TIMESTEPS:
            indices = np.linspace(
                0,
                len(timestamps) - 1,
                MAX_TIMESTEPS,
                dtype=int
            )

            timestamps = [timestamps[i] for i in indices]

    for timestamp in timestamps:

        current = perimeters[timestamp]

        future = {
            h: perimeters[
                timestamp + pd.Timedelta(hours=h)
            ]
            for h in HORIZONS
        }

        if any(p.is_empty for p in future.values()):
            continue

        zone = current.buffer(BUFFER)
        xmin, ymin, xmax, ymax = zone.bounds

        for x in np.arange(
            np.floor(xmin / GRID_SIZE) * GRID_SIZE
            + GRID_SIZE / 2,
            xmax,
            GRID_SIZE
        ):
            for y in np.arange(
                np.floor(ymin / GRID_SIZE) * GRID_SIZE
                + GRID_SIZE / 2,
                ymax,
                GRID_SIZE
            ):

                point = Point(x, y)

                if not zone.covers(point):
                    continue

                if current.covers(point):
                    continue

                row = {
                    "fire_id": fire_id,
                    "timestamp": timestamp,
                    "cell_id": f"{int(x)}_{int(y)}",
                    "distance_to_fire": current.distance(point),
                    "geometry": point
                }

                for h in HORIZONS:
                    row[f"burned_{h}h"] = int(
                        future[h].covers(point)
                    )

                rows.append(row)

    print("Observations sélectionnées :", len(timestamps))
    print("Nombre total de cellules :", len(rows))

if not rows:
    raise RuntimeError("Aucune cellule générée.")

cells = gpd.GeoDataFrame(
    rows,
    geometry="geometry",
    crs="EPSG:3310"
).to_crs("EPSG:4326")

cells["longitude"] = cells.geometry.x
cells["latitude"] = cells.geometry.y

cells = cells.drop(columns="geometry")

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

cells.to_csv(
    "data/processed/gofer_cells.csv",
    index=False
)

print("\n===== DATASET FINAL =====")
print("Nombre de lignes :", len(cells))
print("Nombre d'incendies :", cells["fire_id"].nunique())

for h in HORIZONS:
    print(f"\nDistribution +{h}h :")
    print(cells[f"burned_{h}h"].value_counts())

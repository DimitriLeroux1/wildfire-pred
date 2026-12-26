# Wildfire AI — Fire Detection and Spread Prediction

An experimental Python prototype that combines computer vision and geospatial machine learning to detect visible fire/smoke and estimate which nearby grid cells may be affected in the next 1, 3 or 6 hours. The application replays historical GOFER cases; it is **not an operational wildfire warning or live forecast system**.

## Architecture

```mermaid
graph TD
    A[Input image] --> B[YOLO fire and smoke detection]
    B --> C{Detection and manually confirmed historical association}
    C -->|Yes| D[GOFER fire ID and UTC observation time]
    C -->|No| E[No spread prediction]
    D --> F[Candidate grid cells and precomputed features]
    G[ERA5-Land Hourly] --> F
    H[NASADEM terrain] --> F
    I[MODIS vegetation] --> F
    F --> J[Random Forest 1h / 3h / 6h]
    J --> K[Spread score grid]
    K --> L[Streamlit interface / CSV export]
```

YOLO detects image-space bounding boxes; the historical fire perimeter is supplied independently by GOFER. The user must confirm the image/case association. Future GOFER labels are used for retrospective evaluation and visualization, never as RF inputs.

## Data sources

| Source | Variables / role | Spatial / temporal resolution | Reference |
|---|---|---|---|
| D-Fire | Fire and smoke bounding boxes; negative examples | Individual images | [Dataset repository](https://github.com/gaia-solutions-on-demand/DFireDataset) |
| GOFER | Historical California fire perimeters and progression; prediction labels | Hourly perimeters, 2019–2021 | [Dataset and publication](https://essd.copernicus.org/articles/16/1395/2024/) / [repository](https://github.com/tianjialiu/GOFER) |
| ERA5-Land Hourly | Temperature, dew point, wind components, precipitation, soil moisture | Approximately 11 km; hourly | [Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY) |
| NASADEM | Elevation, slope, aspect | Approximately 30 m; static in this prototype | [Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/NASA_NASADEM_HGT_001) |
| MODIS MOD13Q1 v061 | NDVI and EVI; quality filtering | 250 m; 16-day composites | [Earth Engine catalog](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD13Q1) |

Before submission, document the exact downloaded versions, providers, license/terms, coverage, acquisition dates, native CRS, spatial resolution and limitations in `data/SOURCES.md` or this README. Do not redistribute raw datasets or model weights without checking applicable terms. The GOFER grid is constructed in EPSG:3310 (California Albers) and point coordinates are exported in EPSG:4326. ERA5 and other raster values are sampled at candidate-cell centers; their effective information resolution does not become 1 km through sampling.

## Repository structure

```text
wildfire-prediction/
├── app.py
├── README.md
├── requirements.txt
├── scripts/
│   ├── train_detection.py
│   ├── detect_fire.py
│   ├── prepare_gofer.py
│   ├── fetch_era5.py
│   ├── fetch_terrain.py
│   ├── fetch_vegetation.py
│   ├── merge_data.py
│   ├── train_spread.py
│   ├── visualize_spread.py
│   └── pipeline.py
├── data/processed/
│   ├── gofer_cells.csv
│   ├── era5_weather.csv
│   ├── terrain_data.csv
│   ├── vegetation_data.csv
│   └── spread_data.csv
├── models/
│   ├── rf_spread_1h.pkl
│   ├── rf_spread_3h.pkl
│   └── rf_spread_6h.pkl
├── runs/detect/runs/fire_detection/weights/best.pt
└── outputs/
    ├── metrics/
    ├── maps/
    └── pipeline/
```

The tree is the expected project layout. Data and trained weights are generated locally and are not included with the final three source files.

## Installation (Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing training

Download and prepare D-Fire using the correct class mapping and dataset YAML. Train YOLO with `python src/train_detection.py` and ensure the resulting weights path matches the application setting. Evaluate on a separate image test set with precision, recall and mAP. For reproducible environmental extraction, configure a registered Google Cloud / Earth Engine project and set its ID in the fetch scripts.

```bash
earthengine authenticate --auth_mode=notebook
python src/prepare_gofer.py
python src/fetch_era5.py
python src/fetch_terrain.py
python src/fetch_vegetation.py
python src/merge_data.py
python src/train_spread.py
python src/visualize_spread.py
```

Keep the same GOFER rows and ordering during ERA5 extraction and merging because the earlier script uses `row_id`. Regenerate the environmental extracts if the grid changes. A full historical dataset with multiple fire IDs and both classes is required. The initial prototype uses 1 km grid cells in a 10 km buffer around the observed perimeter, excluding centers already inside that perimeter. Labels are derived from future observed perimeters at the requested horizon.

The RF models consume their named training features (distance to fire, weather, terrain and vegetation, when present). MODIS must use a completed historical composite; the actual publication delay is an additional limitation. The training script uses a grouped split by fire ID (`GroupShuffleSplit`, 20% test groups, seed 42), avoiding a random split of cells from the same fire. The application reconstructs that split only if the original dataset and training configuration are unchanged; persisting actual train/test fire IDs is preferable.

## Running the application

```bash
streamlit run app.py
```

1. Open the local Streamlit address displayed in the terminal.
2. Select an RF horizon (1, 3 or 6 hours) and the YOLO confidence threshold.
3. Upload a fire/smoke image, select a historical GOFER case and its UTC timestamp.
4. Confirm the association only if known; otherwise the application stops after detection.
5. Click **Lancer l’analyse** to view detections, predicted cell scores and optionally the observed GOFER labels.
6. Export a CSV of the selected historical case. Gray cells represent missing input values. The map only includes candidate cells, not the already burned perimeter.

The app reads the precomputed CSV locally and does not require Earth Engine credentials for inference. If the YOLO weights are located elsewhere, specify the path in the sidebar. The spread plot uses the original 1 km projected grid; it is not a satellite basemap.

### CLI alternative

```bash
python src/pipeline.py --list-cases --horizon 3
```

Copy a real fire ID and timestamp from the printed list, then replace the placeholders below. Use `--confirmed` only if the image actually corresponds to the selected historical case.

```bash
python src/pipeline.py \
  --image data/images/example.jpg \
  --fire-id 'FIRE_ID_FROM_LIST' \
  --timestamp 'UTC_TIMESTAMP_FROM_LIST' \
  --horizon 3 --confirmed
```

Each CLI run creates a separate directory under `outputs/pipeline/` with an annotated image and JSON report; if the spread stage runs, it also writes a prediction CSV and PNG grid map.

## Evaluation and results

Report YOLO test precision, recall and mAP from your actual training run. Report RF precision, recall, F1, ROC-AUC, average precision and Brier score for each horizon from `outputs/metrics/rf_metrics.csv`. No measured values are asserted here because the actual training outputs were not provided. Add the measured values and screenshots before submission.

Compare the enriched model against a distance-only baseline on identical held-out fires and rows. Class imbalance makes accuracy insufficient. `predict_proba` scores are not automatically calibrated probabilities, especially after class balancing. The three independently trained horizons are not guaranteed to give monotonic scores.

## Limitations and future work

- YOLO cannot geolocate a fire from a normal photo without additional georeferencing; the current pipeline uses manual historical association and GOFER's initial perimeter.
- ERA5-Land is historical reanalysis, not a live forecast; GOFER perimeters may also be reconstructed retrospectively.
- Missing satellite values reduce coverage; fine grid resolution does not eliminate coarse weather data.
- The current center-point sampling and labeling are simplifications. A richer model could use cell-level vegetation/fuel summaries, wind alignment and independently validated geolocation.
- D-Fire focuses on fire/smoke. If the course requires forest as a separate detection class, additional labeled data/model training are needed; vegetation indices are not a forest detector.
- Validate calibration, robustness and independent fire-event generalization before any real-world use. Never use this prototype to make emergency decisions.

## References

- [Ultralytics training](https://docs.ultralytics.com/modes/train/)
- [Ultralytics inference](https://docs.ultralytics.com/modes/predict/)
- [Google Earth Engine Python API](https://developers.google.com/earth-engine/guides/python_install)
- [Scikit-learn Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [Streamlit documentation](https://docs.streamlit.io/)

## Author

Dimitri Leroux

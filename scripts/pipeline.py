"""Historical wildfire replay: YOLO detection + Random Forest spread scores."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data/processed/spread_data.csv'
MODEL_DIR = ROOT / 'models'
YOLO_PATH = ROOT / 'runs/detect/runs/fire_detection/weights/best.pt'
HORIZONS = (1, 3, 6)
TARGETS = [f'burned_{h}h' for h in HORIZONS]
FIRE_LABELS = {'fire', 'smoke', 'flame', 'flames', 'feu', 'fumee', 'fumée'}


def load_detector(path=YOLO_PATH):
    from ultralytics import YOLO
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Poids YOLO introuvables : {path}')
    return YOLO(str(path))


def load_spread_model(horizon, model_dir=MODEL_DIR):
    if horizon not in HORIZONS:
        raise ValueError(f'Horizon invalide : {horizon}')
    path = Path(model_dir) / f'rf_spread_{horizon}h.pkl'
    if not path.is_file():
        raise FileNotFoundError(f'Modèle RF introuvable : {path}')
    # Only load trusted local models: joblib uses pickle.
    model = joblib.load(path)
    if not hasattr(model, 'feature_names_in_'):
        raise ValueError('Le RF doit avoir été entraîné sur un DataFrame nommé.')
    if set(model.classes_) != {0, 1}:
        raise ValueError('Le RF doit contenir les deux classes 0 et 1.')
    return model


def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path, dtype={'fire_id': str, 'cell_id': str})
    required = {'fire_id', 'timestamp', 'cell_id', 'latitude', 'longitude'}
    if missing := required - set(df.columns):
        raise ValueError(f'Colonnes manquantes : {sorted(missing)}')
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, errors='raise')
    return df


def reconstructed_test_ids(df, model):
    """Recreate original split ONLY if data/training parameters are unchanged."""
    cols = list(model.feature_names_in_) + TARGETS + ['fire_id']
    clean = df.dropna(subset=cols).reset_index(drop=True)
    if clean['fire_id'].nunique() < 2:
        raise ValueError('Au moins deux incendies exploitables sont nécessaires.')
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    _, test_idx = next(splitter.split(clean, groups=clean['fire_id']))
    return sorted(clean.iloc[test_idx]['fire_id'].unique().tolist())


def detect_fire(detector, image, confidence=0.5):
    image = ImageOps.exif_transpose(image).convert('RGB')
    result = detector.predict(source=image, conf=float(confidence), verbose=False)[0]
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            label = str(result.names[int(box.cls.item())])
            detections.append({
                'label': label,
                'confidence': float(box.conf.item()),
                'bbox_xyxy': [float(v) for v in box.xyxy[0].tolist()],
            })
    return {
        'detected': any(d['label'].strip().lower() in FIRE_LABELS for d in detections),
        'detections': detections,
        'image': Image.fromarray(result.plot()[:, :, ::-1].copy()),
    }


def predict_spread(df, model, fire_id, timestamp, horizon):
    """Predict candidate cells using only the RF's named input columns."""
    if horizon not in HORIZONS:
        raise ValueError('Horizon invalide.')
    timestamp = pd.to_datetime(timestamp, utc=True)
    cells = df.loc[(df['fire_id'] == str(fire_id)) & (df['timestamp'] == timestamp)].copy()
    if cells.empty:
        raise ValueError('Aucune observation GOFER pour cet incendie et cette date.')
    if cells['cell_id'].duplicated().any():
        raise ValueError('Cellules en double pour cet incendie et cet instant.')
    features = list(model.feature_names_in_)
    if missing := set(features) - set(cells.columns):
        raise ValueError(f'Features RF manquantes : {sorted(missing)}')
    X = cells[features].apply(pd.to_numeric, errors='coerce')
    valid = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    if not valid.any():
        raise ValueError('Aucune cellule ne possède toutes les features nécessaires.')
    cells['probability'] = np.nan
    positive_idx = list(model.classes_).index(1)
    cells.loc[valid, 'probability'] = model.predict_proba(X.loc[valid])[:, positive_idx]
    return cells


def run_pipeline(detector, image, df, model, fire_id, timestamp, horizon,
                 confirmed=False, confidence=0.5):
    detection = detect_fire(detector, image, confidence)
    if not detection['detected']:
        return detection, None, 'Aucun feu ou fumée détecté au seuil choisi.'
    if not confirmed:
        return detection, None, 'Association image / incendie / date non confirmée.'
    cells = predict_spread(df, model, fire_id, timestamp, horizon)
    return detection, cells, None


def plot_spread(cells, horizon, show_actual=True):
    """Draw exact 1 km cells from the EPSG:3310 grid encoded in cell_id."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    coords = cells['cell_id'].str.extract(r'^(-?\d+)_(-?\d+)$')
    if coords.isna().any().any():
        raise ValueError('cell_id doit respecter le format x_y de prepare_gofer.py.')
    xy = coords.astype(float).to_numpy() / 1000
    target = f'burned_{horizon}h'
    compare = show_actual and target in cells.columns
    fig, axes = plt.subplots(1, 2 if compare else 1, figsize=(12 if compare else 7, 6), squeeze=False, layout='constrained')
    cmap = plt.get_cmap('RdYlGn_r').copy()
    cmap.set_bad('#bdbdbd')
    panels = [(cells['probability'], f'Score RF à +{horizon} h')]
    if compare:
        panels.append((cells[target], f'Observation GOFER à +{horizon} h'))
    for ax, (values, title) in zip(axes.ravel(), panels):
        patches = [Rectangle((x - .5, y - .5), 1, 1) for x, y in xy]
        collection = PatchCollection(patches, cmap=cmap, norm=Normalize(0, 1), edgecolor='none')
        collection.set_array(np.ma.masked_invalid(pd.to_numeric(values, errors='coerce').to_numpy(float)))
        ax.add_collection(collection)
        ax.autoscale_view()
        ax.set_aspect('equal')
        ax.set_title(title)
        ax.set_xlabel('Est (km, EPSG:3310)')
        ax.set_ylabel('Nord (km, EPSG:3310)')
        fig.colorbar(collection, ax=ax, shrink=.75, label='Score' if title.startswith('Score') else '0 = non touchée / 1 = touchée')
    fig.suptitle(f"{cells['fire_id'].iloc[0]} — {cells['timestamp'].iloc[0]}\nGris : données manquantes ; zones déjà brûlées hors grille candidate")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA_PATH)
    parser.add_argument('--yolo', type=Path, default=YOLO_PATH)
    parser.add_argument('--model-dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--fire-id')
    parser.add_argument('--timestamp')
    parser.add_argument('--horizon', type=int, choices=HORIZONS, default=3)
    parser.add_argument('--confidence', type=float, default=.5)
    parser.add_argument('--confirmed', action='store_true', help='Confirm the historical association manually')
    parser.add_argument('--list-cases', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/pipeline')
    args = parser.parse_args()
    df = load_dataset(args.data)
    model = load_spread_model(args.horizon, args.model_dir)
    if args.list_cases:
        ids = reconstructed_test_ids(df, model)
        print('Test reconstitué (valable si entraînement et données inchangés) :')
        print(df.loc[df.fire_id.isin(ids), ['fire_id', 'timestamp']].drop_duplicates().sort_values(['fire_id','timestamp']).to_string(index=False))
        return
    if not all([args.image, args.fire_id, args.timestamp]):
        parser.error('--image, --fire-id et --timestamp sont requis, ou --list-cases')
    if not 0 <= args.confidence <= 1:
        parser.error('--confidence doit être entre 0 et 1')
    detector = load_detector(args.yolo)
    with Image.open(args.image) as image:
        detection, cells, reason = run_pipeline(detector, image, df, model, args.fire_id, args.timestamp, args.horizon, args.confirmed, args.confidence)
    args.output.mkdir(parents=True, exist_ok=True)
    # Unique output directory prevents stale predictions from an earlier run.
    from tempfile import mkdtemp
    output = Path(mkdtemp(prefix='run_', dir=args.output))
    detection['image'].save(output / 'detection.png')
    report = {k: v for k, v in detection.items() if k != 'image'}
    report.update({'mode': 'historical_replay', 'fire_id': args.fire_id,
                   'timestamp': str(pd.to_datetime(args.timestamp, utc=True)),
                   'horizon_hours': args.horizon, 'association_confirmed': args.confirmed,
                   'reason': reason})
    if cells is not None:
        cells.to_csv(output / 'predictions.csv', index=False)
        fig = plot_spread(cells, args.horizon)
        fig.savefig(output / 'spread.png', dpi=150)
        import matplotlib.pyplot as plt
        plt.close(fig)
        report['cells_scored'] = int(cells.probability.notna().sum())
        report['cells_total'] = len(cells)
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(reason or 'Prédiction historique terminée.')
    print(f'Résultats : {output}')


if __name__ == '__main__':
    main()

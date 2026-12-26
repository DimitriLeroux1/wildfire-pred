"""Streamlit interface for the historical wildfire prototype."""
import hashlib
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image

from scripts.pipeline import (
    DATA_PATH, MODEL_DIR, YOLO_PATH, HORIZONS, load_dataset,
    load_detector, load_spread_model, reconstructed_test_ids,
    run_pipeline, plot_spread,
)

st.set_page_config(page_title='Wildfire AI', page_icon='🔥', layout='wide')
st.title('Wildfire AI — Fire detection & spread prediction')
st.caption('Prototype de rejeu historique • GOFER / ERA5-Land / NASADEM / MODIS')
st.warning('Démonstration expérimentale, pas une prévision opérationnelle. YOLO ne géolocalise pas le feu.')


@st.cache_data
def cached_data(path, modified):
    return load_dataset(path)


@st.cache_resource
def cached_detector(path, modified):
    return load_detector(path)


@st.cache_resource
def cached_rf(horizon, modified):
    return load_spread_model(horizon)


with st.sidebar:
    st.header('Paramètres')
    horizon = st.radio('Horizon (heures)', HORIZONS, index=1, horizontal=True)
    confidence = st.slider('Seuil de confiance YOLO', .1, .95, .5, .05)
    test_only = st.checkbox('Incendies du test reconstitué uniquement', value=True)
    st.caption('Cette séparation correspond au test initial seulement si le CSV et les paramètres d’entraînement sont inchangés.')
    show_actual = st.checkbox('Afficher la propagation GOFER réelle', value=True)
    yolo_path = st.text_input('Chemin des poids YOLO', str(YOLO_PATH))

try:
    from pathlib import Path
    yolo_path = Path(yolo_path).expanduser().resolve()
    df = cached_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    rf_path = MODEL_DIR / f'rf_spread_{horizon}h.pkl'
    model = cached_rf(horizon, rf_path.stat().st_mtime_ns)
    ids = reconstructed_test_ids(df, model) if test_only else sorted(df['fire_id'].dropna().unique())
    if not ids:
        raise ValueError('Aucun incendie disponible.')
except (OSError, ValueError, KeyError) as exc:
    st.error(str(exc))
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader('1. Détection')
    uploaded = st.file_uploader('Importer une image', type=['jpg', 'jpeg', 'png'])
    image = None
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert('RGB')
            st.image(image, caption='Image importée', use_container_width=True)
        except (OSError, ValueError) as exc:
            st.error(f'Image invalide : {exc}')
with right:
    st.subheader('2. Contexte historique')
    fire_id = st.selectbox('Incendie GOFER', ids)
    dates = sorted(df.loc[df.fire_id.eq(fire_id), 'timestamp'].dropna().unique())
    timestamp = st.selectbox('Date d’observation (UTC)', dates, format_func=str)
    st.caption('La localisation et le périmètre initial proviennent du cas GOFER sélectionné, pas des pixels YOLO.')
    confirmed = st.checkbox('Je confirme manuellement que cette image est associée à ce cas historique.', key=f'confirm_{fire_id}_{timestamp}_{hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else "none"}')

if st.button('Lancer l’analyse', type='primary', disabled=image is None or timestamp is None):
    try:
        with st.spinner('Détection et calcul des scores…'):
            detector = cached_detector(str(yolo_path), yolo_path.stat().st_mtime_ns)
            detection, cells, reason = run_pipeline(detector, image, df, model, fire_id, timestamp, horizon, confirmed, confidence)
        st.subheader('3. Résultat YOLO')
        st.image(detection['image'], caption='Détections YOLO', use_container_width=True)
        if detection['detections']:
            st.dataframe(detection['detections'], hide_index=True)
        if reason:
            st.warning(reason)
        else:
            st.subheader(f'4. Propagation estimée à +{horizon} h')
            scores = cells['probability'].dropna()
            a, b, c = st.columns(3)
            a.metric('Cellules évaluées', f'{len(scores)}/{len(cells)}')
            b.metric('Score maximum', f'{scores.max():.1%}')
            c.metric('Score moyen', f'{scores.mean():.1%}')
            st.caption('Scores RF non nécessairement calibrés. Les cellules déjà brûlées ne figurent pas dans les cellules candidates.')
            fig = plot_spread(cells, horizon, show_actual)
            st.pyplot(fig)
            plt.close(fig)
            st.download_button('Télécharger les prédictions CSV', cells.to_csv(index=False).encode('utf-8'), file_name=f'predictions_{horizon}h.csv', mime='text/csv')
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        st.error(f'Analyse impossible : {exc}')

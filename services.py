"""Adaptadores reales. No generan respuestas de inferencia simuladas."""
import hashlib
import io
import json
import threading
from pathlib import Path
from agent import InputError, ModelUnavailable

ROOT = Path(__file__).resolve().parent


class TextService:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            try:
                import pandas as pd
                from sklearn.pipeline import Pipeline
                from sklearn.feature_extraction.text import TfidfVectorizer
                from sklearn.svm import LinearSVC
                from texto import preprocesar, preparar_stopwords
                preparar_stopwords()
                df = pd.read_csv(ROOT / 'datos/intenciones.csv')
                tr = df[df.particion == 'entrenamiento']
                model = Pipeline([
                    ('tfidf', TfidfVectorizer(tokenizer=preprocesar, token_pattern=None,
                                             lowercase=False, ngram_range=(1, 2))),
                    ('svm', LinearSVC(C=1.0, class_weight='balanced', random_state=42))])
                model.fit(tr.texto, tr.intencion)
                self.thresholds = json.loads((ROOT / 'resultados/metricas_texto.json').read_text('utf-8'))
                self.model = model
            except Exception as exc:
                raise ModelUnavailable('No está disponible el clasificador de intenciones.') from exc

    def predict(self, text):
        self.load()
        from texto import puntajes
        top, margin = puntajes(self.model, [text])
        label = str(self.model.predict([text])[0])
        if top[0] < self.thresholds['umbral_score'] or margin[0] < self.thresholds['umbral_margen']:
            label = 'desconocida'
        return label, {'score': float(top[0]), 'margin': float(margin[0]),
                       'calibrated_probability': False}


class VisionService:
    def __init__(self):
        self.model = None
        self.lock = threading.Lock()

    def load(self):
        with self.lock:
            if self.model is not None:
                return
            try:
                import tensorflow as tf
                path = ROOT / 'resultados/exploraia_visual.keras'
                manifest = json.loads((ROOT / 'model_manifest.json').read_text('utf-8'))
                if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['visual_sha256']:
                    raise ValueError('Integridad del modelo no verificada')
                self.model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
            except Exception as exc:
                raise ModelUnavailable('No está disponible el modelo visual.') from exc

    def predict(self, data):
        if not isinstance(data, bytes) or not data or len(data) > 5 * 1024 * 1024:
            raise InputError('La imagen debe pesar entre 1 byte y 5 MB.')
        import warnings
        import numpy as np
        from PIL import Image, ImageOps, UnidentifiedImageError
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(data)) as original:
                    if original.format not in {'PNG', 'JPEG'}:
                        raise InputError('Solo se admiten PNG y JPEG.')
                    if original.width * original.height > 16_000_000:
                        raise InputError('La imagen supera 16 megapíxeles.')
                    if original.width < 32 or original.height < 32:
                        raise InputError('La imagen debe medir al menos 32 por 32 píxeles.')
                    image = ImageOps.exif_transpose(original).convert('RGB')
                    image = ImageOps.pad(image, (224, 224), method=Image.Resampling.BILINEAR, color=(0,0,0))
                    x = np.asarray(image, dtype=np.float32)[None, ...]
        except InputError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
                Image.DecompressionBombWarning) as exc:
            raise InputError('No fue posible leer una imagen válida.') from exc
        self.load()
        with self.lock:
            probabilities = np.asarray(self.model(x, training=False))[0]
        if probabilities.shape != (5,) or not np.isfinite(probabilities).all():
            raise ModelUnavailable('La inferencia devolvió una salida no válida.')
        labels = ['abrasión', 'hematoma', 'quemadura', 'laceración', 'sin lesión etiquetada']
        i = int(probabilities.argmax())
        p = float(probabilities[i])
        return {'categoria': labels[i] if p >= .60 else None, 'puntaje': p,
                'abstencion': p < .60, 'umbral': .60,
                'puntajes': dict(zip(labels, map(float, probabilities))),
                'advertencia': 'Softmax no calibrado. No es diagnóstico ni probabilidad clínica.'}

"""Model inference: the input remains 0-255; the model scales internally."""
import hashlib
import json
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class Predictor:
    def __init__(self):
        import tensorflow as tf
        self.tf = tf
        self.metadata = json.loads((ROOT / 'model/model_metadata.json').read_text(encoding='utf-8'))
        path = ROOT / 'model/final_model.keras'
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.metadata['final_model_sha256']:
            raise RuntimeError('Model checksum does not match metadata')
        self.model = tf.keras.models.load_model(path, compile=False)
        self.lock = threading.Lock()

    def predict(self, raw):
        tf = self.tf
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(tf.cast(image, tf.float32), [224, 224], method='bilinear', antialias=False)
        with self.lock:
            score = float(self.model(tf.expand_dims(image, 0), training=False).numpy()[0][0])
        threshold = float(self.metadata['threshold'])
        return {'prediction': 'Parasitized' if score >= threshold else 'Uninfected', 'score': score, 'threshold': threshold, 'model_version': self.metadata['model_version']}

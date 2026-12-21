"""CellScope production web application and single-cell prediction API."""
import io
import logging
import threading
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / 'frontend' / 'dist'
app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024
_predictor = None
_load_lock = threading.Lock()

def predictor():
    global _predictor
    if _predictor is None:
        with _load_lock:
            if _predictor is None:
                from backend.inference import Predictor
                _predictor = Predictor()
    return _predictor

@app.errorhandler(413)
def too_large(_):
    return jsonify(error='Image must be 8 MB or smaller.'), 413

@app.get('/api/health')
def health():
    try:
        predictor()
        return jsonify(status='ready')
    except Exception:
        logging.exception('Model initialization failed')
        return jsonify(status='unavailable'), 503

@app.post('/api/predict')
def predict():
    upload = request.files.get('image')
    if not upload or not upload.filename:
        return jsonify(error='Choose a PNG or JPEG image first.'), 400
    raw = upload.read()
    if not raw:
        return jsonify(error='The selected file is empty.'), 400
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format not in ('PNG', 'JPEG'):
                return jsonify(error='Only PNG and JPEG images are supported.'), 400
            if image.width * image.height > 16_000_000:
                return jsonify(error='Image dimensions are too large.'), 400
            image.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error='Could not read this image. Choose a valid PNG or JPEG.'), 400
    try:
        return jsonify(predictor().predict(raw))
    except Exception:
        logging.exception('Prediction failed')
        return jsonify(error='The model is unavailable. Please try again later.'), 503

@app.get('/')
def index():
    return send_from_directory(STATIC, 'index.html')

@app.get('/<path:path>')
def assets(path):
    if path.startswith('api/'):
        return jsonify(error='Not found'), 404
    if (STATIC / path).is_file():
        return send_from_directory(STATIC, path)
    return send_from_directory(STATIC, 'index.html')

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8000, debug=False)

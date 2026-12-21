# CellScope website

CellScope is an educational React + Vite website with an animated microscopy-inspired illustration, accessible reduced-motion support, a single-cell upload flow, and contextual model results. The Flask API serves the built frontend and `/api/predict`. The design illustration is not an actual microscopy image.

Development: install Node dependencies with `cd frontend && npm ci`, then `npm run dev`. Run `python app.py` from the project root using the documented Python environment; Vite proxies `/api` to port 8000. For production use `npm run build` and serve with the Dockerfile.

Only PNG and JPEG files up to 8 MB and 16 million pixels are accepted. Images are not retained by the application; the web server may use temporary files while handling uploads. The backend cannot verify whether the uploaded image is an actual blood-cell image.

The model expects RGB, float32 pixels in 0-255, resized with TensorFlow bilinear to 224x224. It scales internally; no external division is allowed. Threshold is 0.35. The score is not a calibrated clinical probability. The displayed test metrics are recorded results, not real-world clinical performance.

The two optional sample images are from the NIH/NLM training split (C100P61ThinF_IMG_20150918_144104_cell_128.png and C100P61ThinF_IMG_20150918_144104_cell_162.png); their buttons reflect dataset labels, not guaranteed model predictions.

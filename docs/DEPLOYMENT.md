# Deployment

The project uses a multi-stage Dockerfile: Node builds the React static bundle; the Python 3.12 runtime installs Flask, Gunicorn, Pillow and TensorFlow CPU, and serves both frontend and API on port 8000. Only the saved final model, metadata, runtime code and built frontend are included. The dataset and experiment outputs are excluded from the image. One worker keeps the model memory footprint contained.

## Local Docker check

From the project root, run `docker build -t cellscope .` then `docker run --rm -p 8000:8000 cellscope`. Visit `http://localhost:8000`. The readiness endpoint `/api/health` loads and verifies the model; allow time for its first initialization. Test an individual cropped cell using the upload page. Docker and registry access are needed.

## Dokploy

1. Create a GitHub repository and push this project, including `model/final_model.keras`, `model/model_metadata.json`, and `frontend/package-lock.json`. Never commit `data/raw`, credentials, environments, or per-image predictions.
2. In Dokploy, create an Application and connect the repository and branch. Select Dockerfile build, with the repository root as context.
3. Configure the domain and container port **8000**, configure DNS and HTTPS according to your server and provider, then deploy.
4. Check build logs, `/api/health`, and a real image prediction. Enable auto-deploy for the selected branch and confirm a subsequent push triggers a successful deployment.

The model was trained with TensorFlow 2.22 / Keras 3.16, so runtime compatibility must be verified in the actual container. A small model file does not imply the TensorFlow runtime has a small memory or image footprint. Images are not retained by the application, although temporary upload files may be used during a request. No domain, GitHub repository, server access or deployed URL has been configured by this document.

## Working copy and repository history

The private GitHub repository was populated using the GitHub integration; this local workspace has separate Git history. For future edits intended to trigger Dokploy, clone the private repository into a fresh folder after authenticating Git, then work and push from that clone. Do not force-push this working copy over the private repository. The repository excludes the full image dataset and intermediate training checkpoints. Download the source dataset separately and retrain if those checkpoints are needed to rerun all training sections.

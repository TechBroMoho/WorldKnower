import hashlib
import io
import os
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from geo_utils import COUNTRIES, COUNTRY_COORDS

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PHOTOS = 8
TOP_K = 5
DIST_DIR = REPO_ROOT / "app" / "frontend" / "dist"


def find_checkpoint():
    explicit = os.environ.get("WORLDKNOWER_CHECKPOINT")
    if explicit:
        return Path(explicit)
    found = sorted((REPO_ROOT / "results" / "checkpoints").rglob("best_*.pth"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


class Predictor:
    def __init__(self):
        self.demo = True
        self.model = None
        self.countries = list(COUNTRIES)
        self.version = "demo"
        self.val_accuracy = None
        self.transform = None
        self.torch = None
        path = find_checkpoint()
        if path is None or not path.exists():
            return
        import torch
        from dataset import build_transforms
        from model import load_checkpoint

        self.torch = torch
        self.model, meta = load_checkpoint(path, device="cpu")
        self.countries = list(meta["countries"])
        self.transform = build_transforms(training=False)
        self.val_accuracy = meta.get("best_val_accuracy")
        self.version = f"{meta['architecture']}:{path.name}"
        self.demo = False

    def probabilities(self, images, raws):
        if self.demo:
            import random

            rows = []
            for raw in raws:
                seed = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
                rng = random.Random(seed)
                weights = [rng.random() ** 3 for _ in self.countries]
                total = sum(weights)
                rows.append([w / total for w in weights])
            return rows
        torch = self.torch
        batch = torch.stack([self.transform(image) for image in images])
        with torch.no_grad():
            logits = self.model(batch)
        return torch.softmax(logits, dim=1).tolist()


def combine(rows):
    weights = [max(row) for row in rows]
    total = sum(weights)
    return [sum(w * row[i] for w, row in zip(weights, rows)) / total for i in range(len(rows[0]))]


predictor = Predictor()
app = FastAPI(title="WorldKnower API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


def confidence_label(p):
    if p >= 0.6:
        return "high"
    if p >= 0.3:
        return "medium"
    return "low"


def country_entry(name):
    lat, lon = COUNTRY_COORDS[name]
    return {"country": name, "lat": round(lat, 4), "lon": round(lon, 4)}


@app.get("/api/health")
def health():
    return {"status": "ok", "demo": predictor.demo, "model_version": predictor.version}


@app.get("/api/countries")
def countries():
    return {"countries": [country_entry(c) for c in predictor.countries]}


async def load_image(upload, position):
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Photo {position} is larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
        return image.convert("RGB"), raw
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail=f"Photo {position} does not look like an image.")


@app.post("/api/predict")
async def predict(files: list[UploadFile] = File(...)):
    if len(files) > MAX_PHOTOS:
        raise HTTPException(status_code=400, detail=f"Please use at most {MAX_PHOTOS} photos.")
    loaded = [await load_image(upload, i + 1) for i, upload in enumerate(files)]
    images = [item[0] for item in loaded]
    raws = [item[1] for item in loaded]
    rows = predictor.probabilities(images, raws)
    probs = combine(rows)
    ranked = sorted(zip(predictor.countries, probs), key=lambda pair: pair[1], reverse=True)[:TOP_K]
    predictions = [{**country_entry(name), "probability": round(p, 4)} for name, p in ranked]
    top = predictions[0]
    photos = []
    for row in rows:
        best = max(range(len(row)), key=row.__getitem__)
        photos.append({"top_country": predictor.countries[best], "probability": round(row[best], 4)})
    agreement = sum(1 for photo in photos if photo["top_country"] == top["country"])
    return {
        "top_country": top["country"],
        "confidence": confidence_label(top["probability"]),
        "predictions": predictions,
        "photos": photos,
        "photo_count": len(photos),
        "agreement": agreement,
        "model_version": predictor.version,
        "val_accuracy": predictor.val_accuracy,
        "demo": predictor.demo,
    }


if DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=DIST_DIR / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        candidate = DIST_DIR / path
        if path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST_DIR / "index.html")

# WorldKnower app

A FastAPI backend that serves the trained model and a React frontend that shows the guess, the top five countries and a map.

## Run it

Backend, from the repo root:

    pip install -r requirements.txt -r app/backend/requirements.txt
    python -m uvicorn --app-dir app/backend main:app --port 8000

It loads the newest `best_*.pth` under `results/checkpoints/`. To pick one yourself, set `WORLDKNOWER_CHECKPOINT` to the file path. With no checkpoint it starts in demo mode and the page says so.

Frontend, in a second terminal:

    cd app/frontend
    npm install
    npm run dev

Open http://localhost:5173. For a single process, run `npm run build` once and open http://localhost:8000 instead.

## API

GET /api/health returns status, demo flag and model_version.

GET /api/countries returns the countries the model knows with lat and lon.

POST /api/predict takes a multipart field named file and returns top_country, confidence (high, medium or low), predictions (five entries with country, lat, lon, probability), model_version, val_accuracy and demo.

## Tests

    python -m pytest app/tests

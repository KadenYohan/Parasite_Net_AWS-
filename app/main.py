from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from app.model import load_model, predict


@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield


app = FastAPI(title="ParasiteNet_API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_image(file: UploadFile):
    try:
        image = Image.open(file.file).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return predict(app.state.model, image)
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from app.model import load_model, predict


# 1. What the answer looks like
class Detection(BaseModel):
    class_name: str
    confidence: float


class PredictionResponse(BaseModel):
    counts: dict[str, int]
    total: int
    detections: list[Detection]


# 2. Load the model once, at startup
@asynccontextmanager
async def lifespan(app):
    app.state.model = load_model()
    yield


app = FastAPI(title="ParasiteNet_API", lifespan=lifespan)


# 3. The endpoints
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_image(file: UploadFile):
    try:
        image = Image.open(file.file).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return predict(app.state.model, image)
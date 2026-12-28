from collections import Counter
from pathlib import Path
from ultralytics  import YOLO

WEIGHTS = Path(__file__).parent.parent / "weights" / "ParasiteNet_Aentropyda.pt"
IMGSZ = 1024

def load_model():
    return YOLO(str(WEIGHTS))

def predict(model, image, conf=0.30):
    result = model.predict(image, imgsz=IMGSZ, conf=conf, verbose=False)[0]

    names =     [result.names[int(c)] for c in result.boxes.cls.tolist()] if result.boxes is not None else []
    scores =    [round(float(s), 3) for s in result.boxes.conf.tolist()]

    return {
        "counts": dict(Counter(names)),
        "total": len(names),
        "detections": [
            {"class_name": n, "confidence": s} for n, s in zip(names, scores)
        ],
    }

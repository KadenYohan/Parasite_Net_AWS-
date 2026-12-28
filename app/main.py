from fastapi import FastAPI
app = FastAPI(title="ParasiteNet_API")

@app.get("/health")
def health():
    return {"status": "ok"}
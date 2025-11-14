# src/webapp/main.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.webapp import predictor

app = FastAPI(title="Cotton Yield Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# VERY IMPORTANT
app.include_router(predictor.router, prefix="/api")

@app.get("/")
def root():
    return {"status": "running", "msg": "Cotton yield backend active!"}

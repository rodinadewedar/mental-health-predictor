from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE = Path(__file__).parent

app = FastAPI(title="Student Mental Health Predictor")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
model = joblib.load(BASE / "final_mental_health_model.pkl")


class Student(BaseModel):
    Age: int = Field(ge=13, le=25)
    Gender: Literal["Male", "Female", "Non-binary"]
    Education_Level: Literal["High School", "College", "University"]
    Daily_Social_Media_Hours: float = Field(ge=0, le=24)
    Daily_AI_Tool_Usage_Hours: float = Field(ge=0, le=24)
    Sleep_Hours: float = Field(ge=0, le=24)
    Physical_Activity_Hours: float = Field(ge=0, le=24)
    Physical_Health_Score: float = Field(ge=0, le=100)

    model_config = {"json_schema_extra": {"example": {
        "Age": 19, "Gender": "Male", "Education_Level": "University",
        "Daily_Social_Media_Hours": 5.3, "Daily_AI_Tool_Usage_Hours": 1.2,
        "Sleep_Hours": 7.3, "Physical_Activity_Hours": 1.4,
        "Physical_Health_Score": 70}}}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(s: Student):
    score = model.predict(pd.DataFrame([s.model_dump()]))[0]
    return {"predicted_mental_health_score": round(float(score), 2)}


# Must stay last: serves the web page from the same URL as the API
app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")

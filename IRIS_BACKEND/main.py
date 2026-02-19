from fastapi import FastAPI
from pydantic import BaseModel
import joblib as jb
import numpy as np

model = jb.load("iris_tree_model.pkl")
scaler = jb.load("iris_scaler.pkl")

app = FastAPI()

class IrisRequest(BaseModel):
    SepalLengthCm: float
    SepalWidthCm: float
    PetalLengthCm: float
    PetalWidthCm: float

@app.post("/predict")
def predict_flower(data: IrisRequest):
    raw_data=[[data.SepalLengthCm,data.SepalWidthCm,data.PetalLengthCm,data.PetalWidthCm]]

    scaled_data = scaler.transform(raw_data)

    pred = model.predict(scaled_data)[0]

    return {"prediction":pred}
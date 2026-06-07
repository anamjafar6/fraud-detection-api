from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(
    title="Fraud Detection API",
    description="Credit Card Fraud Detection using XGBoost",
    version="1.0"
)

model = joblib.load("xgb_model.pkl")

class Transaction(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"message": "Fraud Detection API is running! 🚀"}

@app.post("/predict")
def predict(transaction: Transaction):
    if len(transaction.features) != 31:
        raise HTTPException(
            status_code=400,
            detail=f"31 features chahiye, tumne {len(transaction.features)} bheje!"
        )
    
    data = np.array(transaction.features).reshape(1, -1)
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]
    
    if prediction == 1:
        result = "🚨 FRAUD DETECTED"
    else:
        result = "✅ LEGITIMATE TRANSACTION"
    
    return {
        "prediction": result,
        "fraud_probability": round(float(probability), 4)
    }
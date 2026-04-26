from fastapi import FastAPI
import numpy as np
import pickle
app = FastAPI()
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
@app.get("/")
def home():
    return {"message": "Titanic Prediction API is running 🚀"}
@app.post("/predict")
def predict(age: float, fare: float, sex: int):
    
    data = np.array([[age, fare, sex]])
    data = scaler.transform(data)

    prediction = model.predict(data)[0]

    return {
        "prediction": int(prediction),
        "result": "Survived" if prediction == 1 else "Not Survived"
    }
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib

app=FastAPI(title='RouteMind AI API')

model=joblib.load('route_delay_model.pkl')

class Shipment(BaseModel):
    distance:int
    traffic:int
    weather:int
    vehicle:int
    driver_experience:int
    priority:int

@app.get('/')
def home():
    return {'status':'RouteMind AI running'}

@app.post('/predict')
def predict(data:Shipment):
    x=np.array([[data.distance,data.traffic,data.weather,
                 data.vehicle,data.driver_experience,data.priority]])
    delay=float(model.predict(x)[0])

    return {
        'predicted_delay_minutes':round(delay,2),
        'route_action':'Use alternate route' if delay>30 else 'Continue current route'
    }
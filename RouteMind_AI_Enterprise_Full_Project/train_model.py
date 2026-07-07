import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

df=pd.read_csv('data/logistics.csv')

X=df.drop('delay_minutes',axis=1)
y=df['delay_minutes']

model=RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(X,y)

joblib.dump(model,'route_delay_model.pkl')
print('Model trained successfully')
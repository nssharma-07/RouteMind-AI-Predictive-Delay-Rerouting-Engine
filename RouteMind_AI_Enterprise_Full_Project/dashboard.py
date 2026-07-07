import streamlit as st
import joblib
import numpy as np

st.title('🚚 RouteMind AI Dashboard')
st.write('Predict shipment delays and routing decisions')

model=joblib.load('route_delay_model.pkl')

distance=st.number_input('Distance KM',10,1000,100)
traffic=st.slider('Traffic Level',0,2,1)
weather=st.slider('Weather Risk',0,2,0)
vehicle=st.selectbox('Vehicle Type',['Van','Truck'])
experience=st.slider('Driver Experience',0,20,5)
priority=st.selectbox('Priority',['Normal','Urgent'])

if st.button('Predict Delay'):
    x=np.array([[distance,traffic,weather,
                 1 if vehicle=='Truck' else 0,
                 experience,
                 1 if priority=='Urgent' else 0]])
    delay=model.predict(x)[0]

    st.metric('Estimated Delay (minutes)',round(delay,2))

    if delay>30:
        st.error('High Risk: Rerouting Recommended')
    else:
        st.success('Route is Safe')
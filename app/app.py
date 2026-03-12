import streamlit as st
import pickle
import pandas as pd

# load model
model = pickle.load(open("models/student_model.pkl","rb"))

st.title("Student Performance Prediction System")

study_hours = st.slider("Study Hours",1,10)
attendance = st.slider("Attendance",0,100)
assignments = st.slider("Assignments",0,100)
previous_marks = st.slider("Previous Marks",0,100)
sleep_hours = st.slider("Sleep Hours",1,10)

if st.button("Predict"):

    student = pd.DataFrame([[study_hours,attendance,assignments,previous_marks,sleep_hours]],
    columns=[
    "study_hours",
    "attendance",
    "assignments",
    "previous_marks",
    "sleep_hours"
    ])

    prediction = model.predict(student)

    if prediction[0] == 1:
        st.success("Student will PASS")
    else:
        st.error("Student may FAIL")
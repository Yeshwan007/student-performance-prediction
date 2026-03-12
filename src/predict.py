import pickle
import numpy as np

# Load trained model
model = pickle.load(open("models/student_model.pkl", "rb"))

# Example student data
# study_hours, attendance, assignments, previous_marks, sleep_hours
student = np.array([[3, 80, 75, 70, 7]])

# Prediction
prediction = model.predict(student)

# Output result
if prediction[0] == 1:
    print("Student will PASS")
else:
    print("Student may FAIL")
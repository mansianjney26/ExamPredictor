from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # 1. Get data
    hours = float(request.form['hours'])
    attendance = float(request.form['attendance'])
    prev_score = float(request.form['prev_score'])
    
    # 2. Prediction logic
    features = [np.array([hours, attendance, prev_score])]
    prediction = model.predict(features)
    final_val = round(prediction[0], 1)
    
    # 3. Add AI "insight"
    if final_val >= 75:
        msg = "High probability of distinction. Recommendation: Maintain current pace."
    elif final_val >= 40:
        msg = "Average performance projected. Recommendation: Increase study focus."
    else:
        msg = "At risk of failure. Intervention required immediately."

    return render_template('index.html', 
                           prediction=final_val, 
                           status_message=msg)

if __name__ == "__main__":
    app.run(debug=True)
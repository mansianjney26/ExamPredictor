import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression

# Load the data
df = pd.read_csv('student_data.csv')

# Features (Inputs) and Target (Output)
X = df[['Hours', 'Attendance', 'PrevScore']]
y = df['FinalScore']

# Initialize and train the model
model = LinearRegression()
model.fit(X.values, y)

# Save the model as a pickle file
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model trained and saved as model.pkl!")
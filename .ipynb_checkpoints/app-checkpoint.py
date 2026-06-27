from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load Model
model = pickle.load(open("LinearRegressionModel.pkl", "rb"))

# Load Data
car = pd.read_csv("Cleaned_Car_data.csv")

# Clean dropdown data
companies = sorted(car['company'].dropna().unique())
years = sorted(car['year'].dropna().unique(), reverse=True)

# Company -> Car mapping
company_car_dict = {}

for company in companies:
    company_car_dict[company] = sorted(
        car[car['company'] == company]['name'].dropna().unique()
    )

@app.route('/')
def home():
    return render_template(
        'index.html',
        companies=companies,
        company_car_dict=company_car_dict,
        years=years
    )

@app.route('/predict', methods=['POST'])
def predict():

    company = request.form['company']
    name = request.form['name']
    year = int(request.form['year'])
    kms = int(request.form['kms'])
    fuel = request.form['fuel']

    data = pd.DataFrame({
        'name': [name],
        'company': [company],
        'year': [year],
        'kms_driven': [kms],
        'fuel_type': [fuel]
    })

    prediction = model.predict(data)[0]

    return render_template(
        'index.html',
        prediction=f"₹ {int(prediction):,}",
        companies=companies,
        company_car_dict=company_car_dict,
        years=years
    )

if __name__ == "__main__":
    app.run(debug=True)
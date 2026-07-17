import pandas as pd
import pickle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==========================
# Load Dataset
# ==========================

df = pd.read_csv("dataset/car_data.csv")

# ==========================
# Create Label Encoders
# ==========================

car_encoder = LabelEncoder()
fuel_encoder = LabelEncoder()
selling_encoder = LabelEncoder()
transmission_encoder = LabelEncoder()

# ==========================
# Encode Categorical Columns
# ==========================

df["Car_Name"] = car_encoder.fit_transform(df["Car_Name"])
df["Fuel_Type"] = fuel_encoder.fit_transform(df["Fuel_Type"])
df["Selling_type"] = selling_encoder.fit_transform(df["Selling_type"])
df["Transmission"] = transmission_encoder.fit_transform(df["Transmission"])

# ==========================
# Features and Target
# ==========================

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

# ==========================
# Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Create Regression Model
# ==========================

model = LinearRegression()

# ==========================
# Train Model
# ==========================

model.fit(X_train, y_train)

# ==========================
# Prediction
# ==========================

prediction = model.predict(X_test)

# ==========================
# Model Evaluation
# ==========================

print("=" * 50)
print("MODEL PERFORMANCE")
print("=" * 50)

print("R² Score :", r2_score(y_test, prediction))
print("MAE      :", mean_absolute_error(y_test, prediction))
print("MSE      :", mean_squared_error(y_test, prediction))

# ==========================
# Save Model
# ==========================

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(car_encoder, open("car_encoder.pkl", "wb"))
pickle.dump(fuel_encoder, open("fuel_encoder.pkl", "wb"))
pickle.dump(selling_encoder, open("selling_encoder.pkl", "wb"))
pickle.dump(transmission_encoder, open("transmission_encoder.pkl", "wb"))

print("\n✅ Model saved successfully!")
print("✅ Encoders saved successfully!")
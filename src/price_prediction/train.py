from pathlib import Path

import joblib
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from price_prediction.data_cleaning import load_data, clean_data


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = BASE_DIR / "data" / "Bengaluru_House_Data.csv"


# Load and clean data
df = load_data(DATA_PATH)
df = clean_data(df)


# Features and target
X = df[
    [
        "location",
        "total_sqft",
        "bath",
        "balcony",
        "bhk",
        "area_type",
    ]
]

y = df["price"]


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)


# Feature groups
numerical_features = [
    "total_sqft",
    "bath",
    "balcony",
    "bhk",
]

categorical_features = [
    "location",
    "area_type",
]


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            SimpleImputer(strategy="median"),
            numerical_features,
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)


# Model pipeline
model = Pipeline(
    [
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)


# Train
model.fit(X_train, y_train)


# Evaluate
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"MAE: {mae:.2f} lakhs")
print(f"RMSE: {rmse:.2f} lakhs")
print(f"R²: {r2:.4f}")

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# Save model
MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"

MODEL_PATH.parent.mkdir(exist_ok=True)

joblib.dump(model, MODEL_PATH)

print(f"Model saved to: {MODEL_PATH}")
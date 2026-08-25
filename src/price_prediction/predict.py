from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = BASE_DIR / "models" / "house_price_model.joblib"


def load_model():
    return joblib.load(MODEL_PATH)


def predict_price(
    location,
    total_sqft,
    bath,
    balcony,
    bhk,
    area_type,
):
    model = load_model()

    house = pd.DataFrame({
        "location": [location],
        "total_sqft": [total_sqft],
        "bath": [bath],
        "balcony": [balcony],
        "bhk": [bhk],
        "area_type": [area_type],
    })

    prediction = model.predict(house)

    return prediction[0]


if __name__ == "__main__":
    price = predict_price(
        location="Whitefield",
        total_sqft=1200,
        bath=2,
        balcony=1,
        bhk=2,
        area_type="Super built-up  Area",
    )

    print(f"Predicted price: ₹{price:.2f} lakhs")
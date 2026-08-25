import pandas as pd


def load_data(path):
    return pd.read_csv(path)


def convert_sqft_to_num(value):
    try:
        if "-" in value:
            low, high = value.split("-")
            return (float(low) + float(high)) / 2

        return float(value)

    except (ValueError, TypeError):
        return None


def clean_data(df):
    df = df.copy()

    # Drop society because of excessive missing values
    df = df.drop(columns=["society"])

    # Remove rows where essential features are missing
    df = df.dropna(subset=["location", "size"])

    # Extract BHK
    df["bhk"] = df["size"].str.extract(r"(\d+)").astype(int)
    df = df.drop(columns=["size"])

    # Convert total_sqft
    df["total_sqft"] = df["total_sqft"].apply(convert_sqft_to_num)

    # Remove rows where conversion failed
    df = df.dropna(subset=["total_sqft"])

    # Remove clearly unrealistic sqft/BHK observations
    sqft_per_bhk = df["total_sqft"] / df["bhk"]

    df = df[
        (sqft_per_bhk >= 300)
        & (sqft_per_bhk <= 2000)
    ]

    return df
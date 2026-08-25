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

    # Remove society because of excessive missing values
    df = df.drop(columns=["society"])

    # Remove rows missing essential information
    df = df.dropna(subset=["location", "size"])

    # Fill missing numerical values
    df["bath"] = df["bath"].fillna(df["bath"].median())
    df["balcony"] = df["balcony"].fillna(df["balcony"].median())

    # Extract BHK number from size
    df["bhk"] = df["size"].str.extract(r"(\d+)").astype(int)
    df = df.drop(columns=["size"])

    # Convert total_sqft into numerical values
    df["total_sqft"] = df["total_sqft"].apply(convert_sqft_to_num)

    # Remove rows where conversion failed
    df = df.dropna(subset=["total_sqft"])

    # Feature used for outlier detection
    df["sqft_per_bhk"] = df["total_sqft"] / df["bhk"]

    # Remove unrealistic sqft/BHK observations
    df = df[
        (df["sqft_per_bhk"] >= 300)
        & (df["sqft_per_bhk"] <= 2000)
    ]

    # Remove diagnostic feature
    df = df.drop(columns=["sqft_per_bhk"])

    return df
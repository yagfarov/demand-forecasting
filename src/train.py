import joblib
from lightgbm import LGBMRegressor

from src.data import load_data
from src.features import generate_features


def train():

    print("Loading data...")
    df = load_data()

    print("Generating features...")
    df, features = generate_features(df)

    split_date = df["date"].quantile(0.8)

    train = df[df["date"] < split_date]

    X = train[features]
    y = train["sales"]

    print("Training model...")

    model = LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=8,
        random_state=42
    )

    model.fit(X, y)

    print("Saving model...")

    joblib.dump(model, "models/model.pkl")

    print("Done")
    

if __name__ == "__main__":
    train()
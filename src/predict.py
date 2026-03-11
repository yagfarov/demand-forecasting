import pandas as pd
from .features import generate_features

def recursive_forecast(history, model, features, horizon=7):

    history = history.copy()
    preds = []

    for _ in range(horizon):

        X = history.iloc[-1:][features]

        pred = model.predict(X)[0]

        preds.append(pred)

        new_row = history.iloc[-1:].copy()

        new_row["sales"] = pred
        new_row["date"] += pd.Timedelta(days=1)

        history = pd.concat([history,new_row])

        history,_ = generate_features(history)

    return preds
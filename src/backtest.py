from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor
import pandas as pd

def walk_forward(df, features, n_splits=4):

    df = df.sort_values("date")

    unique_dates = df["date"].unique()
    fold_size = len(unique_dates)//(n_splits+1)

    maes = []

    for i in range(1,n_splits+1):

        split_date = unique_dates[i*fold_size]

        train = df[df["date"] < split_date]
        test = df[df["date"] >= split_date]

        X_train = train[features]
        y_train = train["sales"]

        X_test = test[features]
        y_test = test["sales"]

        model = LGBMRegressor()

        model.fit(X_train,y_train)

        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test,preds)

        maes.append(mae)

    return maes
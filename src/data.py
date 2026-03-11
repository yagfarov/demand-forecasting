import pandas as pd
from .config import SAMPLE_ITEMS, HISTORY_DAYS

def load_data():

    sales = pd.read_csv("data/sales_train_evaluation.csv")
    calendar = pd.read_csv("data/calendar.csv")

    # sample items
    sample_ids = sales["id"].drop_duplicates().sample(SAMPLE_ITEMS, random_state=42)
    sales = sales[sales["id"].isin(sample_ids)]

    # limit history
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    last_days = day_cols[-HISTORY_DAYS:]

    sales = sales[
        ["id","item_id","dept_id","cat_id","store_id","state_id"] + last_days
    ]

    # melt
    df = sales.melt(
        id_vars=["id","item_id","dept_id","cat_id","store_id","state_id"],
        var_name="d",
        value_name="sales"
    )

    df = df.merge(calendar[["d","date"]], on="d")

    df["date"] = pd.to_datetime(df["date"])

    # memory optimization
    df["sales"] = df["sales"].astype("int16")

    return df
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, field_validator

from src.config import FEATURES, MIN_HISTORY_ROWS
from src.features import generate_features
from src.predict import recursive_forecast

_model: Any = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model
    _model = joblib.load("models/model.pkl")
    yield


app = FastAPI(
    title="Retail Demand Forecasting API",
    description=(
        "LightGBM-based demand forecasting for retail SKUs. "
        "Принимает историю продаж товара, возвращает прогноз на 7/14/28 дней."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------------------------------- #
#  Schemas                                                                      #
# --------------------------------------------------------------------------- #

class SalesRecord(BaseModel):
    date: str    # "YYYY-MM-DD"
    sales: float


class ForecastRequest(BaseModel):
    item_id: str
    history: list[SalesRecord]
    horizon: int = 7

    @field_validator("horizon")
    @classmethod
    def validate_horizon(cls, v: int) -> int:
        if v not in (7, 14, 28):
            raise ValueError("horizon must be one of: 7, 14, 28")
        return v

    @field_validator("history")
    @classmethod
    def validate_history(cls, v: list[SalesRecord]) -> list[SalesRecord]:
        if len(v) < MIN_HISTORY_ROWS:
            raise ValueError(
                f"history must contain at least {MIN_HISTORY_ROWS} records "
                f"(required to compute lag_28 + rolling_30)"
            )
        return v


class ForecastResponse(BaseModel):
    item_id: str
    horizon: int
    dates: list[str]
    forecast: list[float]


# --------------------------------------------------------------------------- #
#  Endpoints                                                                    #
# --------------------------------------------------------------------------- #

@app.get("/", tags=["health"])
def health():
    return {"status": "ok"}


@app.post("/forecast", response_model=ForecastResponse, tags=["forecast"])
def forecast(request: ForecastRequest) -> ForecastResponse:
    df = pd.DataFrame([r.model_dump() for r in request.history])
    df["date"] = pd.to_datetime(df["date"])
    df["id"] = request.item_id

    df, _ = generate_features(df)

    if df.empty:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Not enough valid history after feature generation. "
                f"Provide at least {MIN_HISTORY_ROWS} consecutive daily records."
            ),
        )

    preds = recursive_forecast(df, _model, FEATURES, horizon=request.horizon)

    last_date = df["date"].max()
    forecast_dates = [
        (last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d")
        for i in range(request.horizon)
    ]

    return ForecastResponse(
        item_id=request.item_id,
        horizon=request.horizon,
        dates=forecast_dates,
        forecast=[round(float(p), 4) for p in preds],
    )

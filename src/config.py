SAMPLE_ITEMS = 500
HISTORY_DAYS = 500

LAGS = [1, 7, 14, 28]
ROLL_WINDOWS = [7, 30]

FEATURES = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_30",
    "rolling_std_7", "rolling_std_30",
    "dayofweek", "month", "is_weekend",
]

# Минимальный размер истории для корректного вычисления всех признаков:
# lag_28 требует 28 дней + rolling_30 требует 30 дней → минимум 31 строка
MIN_HISTORY_ROWS = 31
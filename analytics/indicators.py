from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TrendSummary:
    change_24h: float | None
    change_7d: float | None
    change_30d: float | None
    ma_7d: float | None
    ma_30d: float | None
    volatility: float | None
    transaction_frequency: float | None
    market_activity: float | None
    price_vs_average: float | None
    trend: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prepare_history(history: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    frame = history.copy() if isinstance(history, pd.DataFrame) else pd.DataFrame(history)
    if frame.empty or "timestamp" not in frame.columns or "price" not in frame.columns:
        return pd.DataFrame(columns=["timestamp", "price"])
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame["price"] = pd.to_numeric(frame["price"], errors="coerce")
    frame = frame.dropna(subset=["timestamp", "price"])
    frame = frame[frame["price"] >= 0]
    return frame.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)


def percentage_change(old: float | None, new: float | None) -> float | None:
    if old is None or new is None or pd.isna(old) or pd.isna(new) or old == 0:
        return None
    return (float(new) - float(old)) / float(old) * 100.0


def change_over_period(history: pd.DataFrame | list[dict[str, Any]], hours: int) -> float | None:
    frame = prepare_history(history)
    if len(frame) < 2:
        return None
    latest_time = frame["timestamp"].iloc[-1]
    target = latest_time - pd.Timedelta(hours=hours)
    eligible = frame[frame["timestamp"] <= target]
    if eligible.empty:
        # Require at least 75% of the requested lookback to avoid misleading values.
        total_hours = (latest_time - frame["timestamp"].iloc[0]).total_seconds() / 3600
        if total_hours < hours * 0.75:
            return None
        baseline = frame.iloc[0]
    else:
        baseline = eligible.iloc[-1]
    return percentage_change(float(baseline["price"]), float(frame["price"].iloc[-1]))


def add_moving_averages(history: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    frame = prepare_history(history)
    if frame.empty:
        frame["ma_7d"] = pd.Series(dtype=float)
        frame["ma_30d"] = pd.Series(dtype=float)
        return frame
    indexed = frame.set_index("timestamp")
    indexed["ma_7d"] = indexed["price"].rolling("7D", min_periods=2).mean()
    indexed["ma_30d"] = indexed["price"].rolling("30D", min_periods=3).mean()
    return indexed.reset_index()


def current_moving_average(history: pd.DataFrame | list[dict[str, Any]], days: int) -> float | None:
    frame = prepare_history(history)
    if frame.empty:
        return None
    cutoff = frame["timestamp"].iloc[-1] - pd.Timedelta(days=days)
    values = frame.loc[frame["timestamp"] >= cutoff, "price"]
    if values.empty:
        return None
    return float(values.mean())


def calculate_volatility(history: pd.DataFrame | list[dict[str, Any]]) -> float | None:
    """Return standard deviation of log returns as a percentage."""
    frame = prepare_history(history)
    if len(frame) < 3:
        return None
    positive = frame.loc[frame["price"] > 0, "price"]
    if len(positive) < 3:
        return None
    returns = np.log(positive / positive.shift(1)).dropna()
    if returns.empty:
        return None
    return float(returns.std(ddof=1) * 100)


def calculate_transaction_frequency(history: pd.DataFrame | list[dict[str, Any]]) -> float | None:
    frame = prepare_history(history)
    if len(frame) < 2:
        return None
    span_days = max((frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]).total_seconds() / 86400, 1.0)
    return float(len(frame) / span_days)


def calculate_market_activity(
    history: pd.DataFrame | list[dict[str, Any]],
    activities: pd.DataFrame | list[dict[str, Any]] | None = None,
) -> float | None:
    frame = prepare_history(history)
    if frame.empty:
        return None
    frequency = calculate_transaction_frequency(frame) or 0.0
    recent_cutoff = frame["timestamp"].iloc[-1] - pd.Timedelta(days=7)
    recent_count = int((frame["timestamp"] >= recent_cutoff).sum())
    activity_count = 0
    if activities is not None:
        activity_frame = activities.copy() if isinstance(activities, pd.DataFrame) else pd.DataFrame(activities)
        if not activity_frame.empty and "timestamp" in activity_frame.columns:
            timestamps = pd.to_datetime(activity_frame["timestamp"], utc=True, errors="coerce")
            activity_count = int((timestamps >= recent_cutoff).sum())
    score = min(100.0, frequency * 12 + recent_count * 3 + activity_count * 2)
    return float(score)


def price_position_vs_average(history: pd.DataFrame | list[dict[str, Any]]) -> float | None:
    frame = prepare_history(history)
    if frame.empty:
        return None
    average = frame["price"].mean()
    if average == 0 or pd.isna(average):
        return None
    return (float(frame["price"].iloc[-1]) - float(average)) / float(average) * 100


def determine_trend(history: pd.DataFrame | list[dict[str, Any]]) -> str:
    frame = add_moving_averages(history)
    if len(frame) < 3:
        return "数据不足"
    change_7d = change_over_period(frame, 24 * 7)
    change_30d = change_over_period(frame, 24 * 30)
    latest = frame.iloc[-1]
    ma7 = latest.get("ma_7d")
    ma30 = latest.get("ma_30d")

    positive_signals = 0
    negative_signals = 0
    for change in (change_7d, change_30d):
        if change is not None and change > 3:
            positive_signals += 1
        elif change is not None and change < -3:
            negative_signals += 1
    if pd.notna(ma7) and pd.notna(ma30):
        if ma7 > ma30 * 1.02:
            positive_signals += 1
        elif ma7 < ma30 * 0.98:
            negative_signals += 1

    if positive_signals >= 2 and positive_signals > negative_signals:
        return "上升趋势"
    if negative_signals >= 2 and negative_signals > positive_signals:
        return "下降趋势"
    return "震荡"


def summarize_trend(
    history: pd.DataFrame | list[dict[str, Any]],
    activities: pd.DataFrame | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    frame = prepare_history(history)
    summary = TrendSummary(
        change_24h=change_over_period(frame, 24),
        change_7d=change_over_period(frame, 24 * 7),
        change_30d=change_over_period(frame, 24 * 30),
        ma_7d=current_moving_average(frame, 7),
        ma_30d=current_moving_average(frame, 30),
        volatility=calculate_volatility(frame),
        transaction_frequency=calculate_transaction_frequency(frame),
        market_activity=calculate_market_activity(frame, activities),
        price_vs_average=price_position_vs_average(frame),
        trend=determine_trend(frame),
    )
    return summary.to_dict()


def normalize_price_series(history: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    frame = prepare_history(history)
    if frame.empty:
        frame["normalized"] = pd.Series(dtype=float)
        return frame
    first = frame.loc[frame["price"] > 0, "price"]
    if first.empty:
        frame["normalized"] = np.nan
    else:
        frame["normalized"] = frame["price"] / float(first.iloc[0]) * 100
    return frame


def filter_time_range(history: pd.DataFrame | list[dict[str, Any]], label: str) -> pd.DataFrame:
    frame = prepare_history(history)
    if frame.empty or label == "全部":
        return frame
    mapping = {"24 小时": pd.Timedelta(hours=24), "7 天": pd.Timedelta(days=7), "30 天": pd.Timedelta(days=30), "90 天": pd.Timedelta(days=90)}
    delta = mapping.get(label)
    if delta is None:
        return frame
    cutoff = frame["timestamp"].max() - delta
    return frame[frame["timestamp"] >= cutoff].reset_index(drop=True)

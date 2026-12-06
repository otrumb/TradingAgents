from datetime import datetime


def validate_trade_date(trade_date, current_date: str) -> str:
    value = str(trade_date)
    try:
        canonical = datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d") == value
    except ValueError:
        canonical = False
    if not canonical:
        raise ValueError(f"trade_date must be a date in YYYY-MM-DD format, got {trade_date!r}")
    if value > current_date:
        raise ValueError(f"trade_date cannot be in the future: {value}")
    return value

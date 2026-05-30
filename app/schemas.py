"""
schemas.py
----------
Input validation for the Flask API.
Defines required fields, types, and valid values for a transaction payload.
"""

REQUIRED_FIELDS = {
    "transaction_id":         str,
    "amount":                 (int, float),
    "merchant_category":      str,
    "hour_of_day":            int,
    "day_of_week":            int,
    "is_international":       int,
    "device_type":            str,
    "payment_method":         str,
    "user_account_age_days":  int,
    "transactions_last_1h":   int,
    "transactions_last_24h":  int,
    "amount_last_24h":        (int, float),
    "distinct_merchants_24h": int,
    "is_new_device":          int,
    "distance_from_home_km":  (int, float),
}

VALID_MERCHANT_CATEGORIES = [
    "grocery","restaurant","electronics","clothing","fuel",
    "travel","entertainment","pharmacy","online_retail","utilities",
]
VALID_DEVICE_TYPES    = ["mobile","desktop","tablet","pos_terminal"]
VALID_PAYMENT_METHODS = ["card","upi","netbanking","wallet"]


def validate_transaction(data: dict) -> list:
    """Returns list of validation errors (empty = valid)."""
    errors = []

    for field, expected_type in REQUIRED_FIELDS.items():
        if field not in data:
            errors.append(f"Missing required field: '{field}'")
            continue
        if not isinstance(data[field], expected_type):
            errors.append(f"Field '{field}' must be {expected_type}, got {type(data[field])}")

    if "merchant_category" in data and data["merchant_category"] not in VALID_MERCHANT_CATEGORIES:
        errors.append(f"Invalid merchant_category. Valid: {VALID_MERCHANT_CATEGORIES}")

    if "device_type" in data and data["device_type"] not in VALID_DEVICE_TYPES:
        errors.append(f"Invalid device_type. Valid: {VALID_DEVICE_TYPES}")

    if "payment_method" in data and data["payment_method"] not in VALID_PAYMENT_METHODS:
        errors.append(f"Invalid payment_method. Valid: {VALID_PAYMENT_METHODS}")

    if "hour_of_day" in data and not (0 <= data["hour_of_day"] <= 23):
        errors.append("hour_of_day must be between 0 and 23")

    if "day_of_week" in data and not (0 <= data["day_of_week"] <= 6):
        errors.append("day_of_week must be between 0 (Mon) and 6 (Sun)")

    if "amount" in data and data["amount"] <= 0:
        errors.append("amount must be positive")

    return errors

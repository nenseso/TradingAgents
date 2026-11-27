import json
import os
from datetime import datetime
from io import StringIO

import pandas as pd

from tradingagents.dataflows.errors import VendorNotConfiguredError, VendorUnavailableError
from tradingagents.dataflows.net import get_scrubbed

API_BASE_URL = "https://www.alphavantage.co/query"

# Network timeout (seconds) so a stalled Alpha Vantage request can't hang the
# CLI/agents indefinitely (#990).
REQUEST_TIMEOUT = 30


class AlphaVantageNotConfiguredError(VendorNotConfiguredError):
    """Raised when Alpha Vantage is selected but no API key is configured.

    A VendorNotConfiguredError (and thus still a ValueError), so the routing
    layer's "vendor unavailable" handling and existing ValueError callers both
    keep working.
    """
    pass


_key_index = 0


def get_api_keys() -> list[str]:
    """Retrieve all configured API keys for Alpha Vantage from environment variables.

    Supports multiple keys separated by commas, semicolons, or newlines
    (e.g., ALPHA_VANTAGE_API_KEY=key1,key2,key3).
    """
    raw = os.getenv("ALPHA_VANTAGE_API_KEY", "")
    if not raw or not raw.strip():
        raise AlphaVantageNotConfiguredError(
            "ALPHA_VANTAGE_API_KEY environment variable is not set."
        )
    keys = [
        k.strip()
        for k in raw.replace("\n", ",").replace(";", ",").split(",")
        if k.strip()
    ]
    if not keys:
        raise AlphaVantageNotConfiguredError(
            "ALPHA_VANTAGE_API_KEY environment variable contains no valid keys."
        )
    return keys


def get_api_key() -> str:
    """Retrieve the primary API key for Alpha Vantage."""
    return get_api_keys()[0]


def format_datetime_for_api(date_input, end_of_day: bool = False) -> str:
    """Convert various date formats to the YYYYMMDDTHHMM Alpha Vantage expects.

    A plain date means midnight, which is the start of that day. For the end of
    a window pass ``end_of_day`` so the day itself is inside it, rather than
    dropping everything published on the analysis date.
    """
    if isinstance(date_input, str):
        # If already in correct format, return as-is
        if len(date_input) == 13 and 'T' in date_input:
            return date_input
        # Try to parse common date formats
        try:
            dt = datetime.strptime(date_input, "%Y-%m-%d")
            return dt.strftime("%Y%m%dT2359" if end_of_day else "%Y%m%dT0000")
        except ValueError:
            try:
                dt = datetime.strptime(date_input, "%Y-%m-%d %H:%M")
                return dt.strftime("%Y%m%dT%H%M")
            except ValueError:
                raise ValueError(f"Unsupported date format: {date_input}") from None
    elif isinstance(date_input, datetime):
        return date_input.strftime("%Y%m%dT%H%M")
    else:
        raise ValueError(f"Date must be string or datetime object, got {type(date_input)}")


class AlphaVantageRateLimitError(VendorUnavailableError):
    """Raised when the Alpha Vantage API rate limit is exceeded."""
    pass


def _make_api_request(function_name: str, params: dict) -> dict | str:
    """Helper function to make API requests with round-robin multi-key support.

    Raises:
        AlphaVantageRateLimitError: When all API keys exceed their rate limit
        AlphaVantageNotConfiguredError: When API keys are invalid or missing
    """
    keys = get_api_keys()
    global _key_index

    # Handle entitlement parameter if present in params or global variable
    current_entitlement = globals().get('_current_entitlement')

    last_rate_limit: AlphaVantageRateLimitError | None = None
    last_not_configured: AlphaVantageNotConfiguredError | None = None

    for attempt in range(len(keys)):
        current_key = keys[(_key_index + attempt) % len(keys)]
        api_params = params.copy()
        api_params.update({
            "function": function_name,
            "apikey": current_key,
            "source": "trading_agents",
        })

        entitlement = api_params.get("entitlement") or current_entitlement
        if entitlement:
            api_params["entitlement"] = entitlement
        elif "entitlement" in api_params:
            api_params.pop("entitlement", None)

        response = get_scrubbed(
            API_BASE_URL, params=api_params, timeout=REQUEST_TIMEOUT, secret=current_key
        )
        response_text = response.text

        # Error responses are JSON; data responses are usually CSV (or data-keyed JSON).
        try:
            response_json = json.loads(response_text)
        except json.JSONDecodeError:
            _key_index = (_key_index + attempt + 1) % len(keys)
            return response_text

        # Alpha Vantage can echo the key in its notices; error text reaches logs.
        def scrubbed(text: str, key: str = current_key) -> str:
            return text.replace(key, "***") if key else text

        # Alpha Vantage reports problems via "Information" / "Note".
        notice = response_json.get("Information") or response_json.get("Note")
        if notice:
            notice = scrubbed(notice)
            low = notice.lower()
            if "premium" in low:
                raise AlphaVantageRateLimitError(f"Alpha Vantage rate limit exceeded: {notice}")
            if any(m in low for m in ("rate limit", "requests per day", "call frequency")):
                last_rate_limit = AlphaVantageRateLimitError(f"Alpha Vantage rate limit exceeded: {notice}")
                continue
            if "api key" in low or "apikey" in low:
                last_not_configured = AlphaVantageNotConfiguredError(f"Alpha Vantage API key invalid or missing: {notice}")
                continue

        # A call it rejects comes back as {"Error Message": ...}, for an unknown
        # symbol and for a malformed call alike, so it says nothing about the
        # instrument (#1442).
        rejection = response_json.get("Error Message")
        if rejection:
            raise VendorUnavailableError(f"Alpha Vantage rejected the request: {scrubbed(rejection)}")

        # Valid non-error JSON response
        _key_index = (_key_index + attempt + 1) % len(keys)
        return response_text

    if last_rate_limit:
        raise last_rate_limit
    if last_not_configured:
        raise last_not_configured


def _filter_csv_by_date_range(csv_data: str, start_date: str, end_date: str) -> str:
    """
    Filter CSV data to include only rows within the specified date range.

    Args:
        csv_data: CSV string from Alpha Vantage API
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format

    Returns:
        Filtered CSV string
    """
    if not csv_data or csv_data.strip() == "":
        return csv_data

    # Deliberately unguarded: TIME_SERIES_DAILY_ADJUSTED returns the full series
    # up to today, so this trim is the only thing keeping bars after end_date out
    # of a historical run. Swallowing a parse failure would serve the untrimmed
    # body, and with it future prices.
    df = pd.read_csv(StringIO(csv_data))

    # Assume the first column is the date column (timestamp)
    date_col = df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])

    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    filtered_df = df[(df[date_col] >= start_dt) & (df[date_col] <= end_dt)]

    return filtered_df.to_csv(index=False)

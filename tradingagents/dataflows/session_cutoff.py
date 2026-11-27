"""Point-in-time cutoffs for US equities and US-listed ETFs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from tradingagents.dataflows.symbols import crypto_base, normalize_symbol, safe_ticker_component

NEW_YORK = ZoneInfo("America/New_York")
_FOREIGN_SUFFIXES = (
    ".HK", ".L", ".T", ".TO", ".V", ".SS", ".SZ", ".BJ", ".DE", ".F", ".PA", ".AS",
    ".SW", ".AX", ".KS", ".KQ", ".TW", ".TWO", ".SI", ".SG", ".MI", ".MC", ".BR",
    ".ST", ".OL", ".CO", ".HE", ".SA", ".MX", ".NS", ".BO", ".JO", ".NZ", ".IS",
)
_CRYPTO_SUFFIXES = ("-USD", "-USDT", "-USDC")


@dataclass(frozen=True, slots=True)
class CutoffDecision:
    as_of_date: str
    now_utc: datetime
    ny_date: str
    session_state: str
    is_session_day: bool
    session_open_utc: datetime | None
    session_close_utc: datetime | None
    expected_completed_session: str
    calendar_available: bool
    degradation_reason: str | None = None


def utc_now() -> datetime:
    return datetime.now(UTC)


def as_utc(value: datetime) -> datetime:
    return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)


def is_supported_xnys_instrument(ticker: str, asset_type: str = "stock") -> tuple[bool, str | None]:
    canonical = safe_ticker_component(normalize_symbol(ticker))
    if (
        asset_type not in {"stock", "etf"}
        or crypto_base(canonical)
        or canonical.endswith(_CRYPTO_SUFFIXES + _FOREIGN_SUFFIXES + ("=X", "=F"))
        or "^" in canonical
    ):
        return False, "This price diagnostic supports US equities and US-listed ETFs (XNYS) only."
    return True, None


def xnys_calendar():
    import exchange_calendars

    return exchange_calendars.get_calendar("XNYS")


def resolve_xnys_cutoff(as_of_date: str, now_utc: datetime | None = None) -> CutoffDecision:
    requested = date.fromisoformat(as_of_date)
    moment = as_utc(now_utc) if now_utc is not None else utc_now()
    today = moment.astimezone(NEW_YORK).date()
    ny_date = today.isoformat()
    try:
        calendar = xnys_calendar()
        is_session = bool(calendar.is_session(ny_date))
        opens = calendar.session_open(ny_date).to_pydatetime() if is_session else None
        closes = calendar.session_close(ny_date).to_pydatetime() if is_session else None
        if not is_session:
            session_state = "closed"
        elif moment < opens:
            session_state = "pre"
        elif moment < closes:
            session_state = "regular"
        else:
            session_state = "post"
        # A host in a timezone ahead of New York can already be dated tomorrow.
        # Such a request still cannot observe a New York session before its close.
        last_allowed = min(requested, today)
        if requested < today or session_state != "post":
            last_allowed -= timedelta(days=1)
        expected = calendar.date_to_session(last_allowed.isoformat(), direction="previous")
        return CutoffDecision(
            as_of_date, moment, ny_date, session_state, is_session, opens, closes,
            expected.date().isoformat(), True,
        )
    except Exception as exc:
        prior = min(requested, today) - timedelta(days=1)
        while prior.weekday() >= 5:
            prior -= timedelta(days=1)
        return CutoffDecision(
            as_of_date, moment, ny_date, "closed", False, None, None, prior.isoformat(),
            False, f"XNYS calendar unavailable ({type(exc).__name__}); using an earlier weekday bound.",
        )


def is_same_day_bar_acceptable(
    cutoff: CutoffDecision, *, request_started_utc: datetime | None, source_complete: bool = True,
) -> bool:
    """Accept a current-session bar only with a dated post-close retrieval."""
    return bool(
        cutoff.expected_completed_session == cutoff.ny_date
        and cutoff.calendar_available
        and cutoff.session_close_utc is not None
        and cutoff.now_utc >= cutoff.session_close_utc
        and request_started_utc is not None
        and as_utc(request_started_utc) >= cutoff.session_close_utc
        and source_complete
    )

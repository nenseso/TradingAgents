from datetime import date

import pytest

from tradingagents.dataflows.reconciliation import (
    MetricObservation,
    compare_as_of,
    filter_insider_records,
    reconcile_metrics,
)


def metric(**overrides):
    data = {
        "name": "Operating margin",
        "value": 0.2,
        "source": "SEC 10-K",
        "period_type": "FY",
        "definition": "GAAP operating income / revenue",
        "published_at": date(2026, 1, 1),
        "period_start": date(2025, 1, 1),
        "period_end": date(2025, 12, 31),
        "fiscal_basis": "calendar",
        "accounting": "GAAP",
    }
    data.update(overrides)
    return MetricObservation.model_validate(data)


@pytest.mark.unit
def test_period_difference_is_not_called_a_data_conflict():
    result = reconcile_metrics(metric(period_type="MRQ"), metric(period_type="FY", value=0.3))
    assert result["grade"] == "A"
    assert result["category"] == "PERIOD"
    assert result["risk_eligible"] is False


@pytest.mark.unit
def test_net_capex_bridge_is_reconciled_with_explicit_subsidy():
    result = reconcile_metrics(
        metric(name="Capital expenditure", value=110, definition="gross capex"),
        metric(name="Capital expenditure", value=100, definition="net capex"),
        adjustments=[-10],
    )
    assert result["grade"] == "A"
    assert result["category"] == "GROSS_NET_CAPEX"


@pytest.mark.unit
def test_unexplained_material_difference_is_class_c():
    result = reconcile_metrics(metric(value=0.2), metric(value=0.4, source="vendor snapshot"))
    assert result["grade"] == "C"
    assert result["risk_eligible"] is True


@pytest.mark.unit
def test_as_of_rejects_observations_published_later():
    result = compare_as_of(
        metric(published_at=date(2026, 10, 17)).model_dump(),
        metric().model_dump(),
        "2026-10-16",
    )
    assert result["grade"] == "UNAVAILABLE"


@pytest.mark.unit
def test_future_insider_records_are_removed_and_counted():
    kept, removed = filter_insider_records(
        [{"date": "2026-10-15", "id": 1}, {"date": "2050-01-01", "id": 2}],
        "2026-10-16",
    )
    assert [row["id"] for row in kept] == [1]
    assert removed == 1


@pytest.mark.unit
def test_insider_price_anomaly_flagged():
    import pandas as pd
    # Market close is 900.0, exercise price is 185.0 (deviation > 30%)
    closes = pd.Series([900.0], index=pd.to_datetime(["2026-10-15"]))
    records = [
        {"transaction_date": "2026-10-15", "Shares": 1000, "Price": 185.0, "Insider": "Exec A"},
        {"transaction_date": "2026-10-15", "Shares": 500, "Price": 895.0, "Insider": "Exec B"},
    ]
    kept, removed = filter_insider_records(
        records, "2026-10-16", ticker="MU", fetch_closes=lambda *a: closes
    )
    assert len(kept) == 2
    assert kept[0]["status"] == "PRICE_ANOMALY"
    assert kept[0]["price_anomaly"] is True
    assert "PRICE_ANOMALY" not in kept[1].get("status", "")


@pytest.mark.unit
def test_future_insider_rows_from_dataframe_index_are_removed():
    from unittest.mock import patch

    import pandas as pd

    from tradingagents.dataflows.vendors.yahoo import fundamentals

    frame = pd.DataFrame({"Insider": ["past", "future"]},
                         index=pd.to_datetime(["2026-10-15", "2050-01-01"]))
    with patch.object(fundamentals, "yf_retry", return_value=frame), \
         patch.object(fundamentals, "vendor_reachable", return_value=True), \
         patch.object(fundamentals, "withhold_undisclosed_trades", return_value=None):
        output = fundamentals.get_insider_transactions("AAPL", "2026-10-16")
    assert "Removed future/invalid records: 1" in output
    assert "past" in output and "2050-01-01" not in output


def test_alpha_vantage_insider_rows_older_than_a_year_are_omitted():
    import json
    from unittest.mock import patch

    from tradingagents.dataflows.vendors.alpha_vantage import news

    rows = [{"transaction_date": d, "shares": "1"} for d in ("2026-10-15", "2025-10-17", "2025-10-16", "2003-09-30")]
    with patch.object(news, "_make_api_request", return_value=json.dumps({"data": rows})), \
         patch.object(news, "withhold_undisclosed_trades", return_value=None):
        payload = json.loads(news.get_insider_transactions("MU", "2026-10-16"))
    assert [r["transaction_date"] for r in payload["data"]] == ["2026-10-15", "2025-10-17", "2025-10-16"]
    assert payload["omitted_before_2025-10-16"] == 1


def test_unrelated_metrics_and_unknown_period_are_never_class_a():
    assert reconcile_metrics(metric(name='Revenue'), metric(name='Net income'))['grade'] == 'C'
    assert reconcile_metrics(metric(period_type='UNKNOWN'), metric(period_type='UNKNOWN'))['grade'] == 'C'


def test_period_difference_cannot_hide_an_accounting_conflict():
    result = reconcile_metrics(metric(period_type='MRQ', accounting='NON_GAAP'), metric())
    assert result['grade'] == 'C'

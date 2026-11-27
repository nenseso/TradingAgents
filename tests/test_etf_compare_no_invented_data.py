"""ETF mode, compare mode and the cash benchmark report "unavailable" instead of inventing values.

Every test mocks the network. Tickers that do not exist (ACME, ZZETF, AAA ...) are used wherever the
behaviour does not depend on a real symbol.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tradingagents import benchmark, compare_flow
from tradingagents.dataflows.vendors import etf

pytestmark = pytest.mark.unit

HORIZON = 60


def _fred_down(*_a, **_k):
    raise ConnectionError("FRED unreachable")


# --- cash benchmark (benchmark.py) ------------------------------------------------------------


def test_dtb3_failure_gives_no_yield_and_renders_as_unavailable():
    with patch("tradingagents.dataflows.vendors.fred._request", _fred_down):
        rate = benchmark._get_dtb3_rate("2026-10-21", HORIZON)
        assert rate["annual_yield"] is None
        assert rate["horizon_yield"] is None
        assert rate["series"].startswith("unavailable")

        for lang, word in (("en", "unavailable"), ("zh-CN", "不可用")):
            with patch("tradingagents.agents.context.is_etf_instrument", return_value=False), \
                 patch.object(benchmark, "get_latest_etf_scenario_estimate", return_value=None):
                result = benchmark.benchmark_estimate(
                    "2026-10-21",
                    {"evaluation_horizon_days": HORIZON, "output_language": lang},
                    target_ticker="ACME",
                    current_position=10,
                )
            assert result["expected_return"] is None
            text = benchmark.render_benchmark(result)
            assert word in text
            assert "4.12" not in text
            assert "0.98" not in text


def test_dtb3_success_scales_the_annual_yield_to_the_horizon():
    obs = {"observations": [{"date": "2026-10-20", "value": "1.23"}]}
    with patch("tradingagents.dataflows.vendors.fred._request", return_value=obs):
        rate = benchmark._get_dtb3_rate("2026-10-21", HORIZON)
    assert rate["annual_yield"] == pytest.approx(0.0123)
    assert rate["horizon_yield"] == pytest.approx(0.0123 * HORIZON / 252.0)


def test_beta_anchors_are_unavailable_without_a_cash_yield():
    betas = {"AAA": {"beta_long": 1.1, "beta_60d": 1.2}}
    scenarios = [{"name": "bull", "expected_return": 0.05}]
    anchors = benchmark.calculate_scenario_beta_anchors(betas, scenarios, cash_yield=None)
    assert anchors["AAA"]["bull"]["anchor_return"] is None
    assert anchors["AAA"]["bull"]["status"] == "unavailable"
    with pytest.raises(TypeError):
        benchmark.calculate_scenario_beta_anchors(betas, scenarios)  # no silent default cash yield


# --- ETF data (etf.py) ------------------------------------------------------------------------


def test_treasury_yield_is_none_when_fred_fails():
    with patch("tradingagents.dataflows.vendors.fred._request", _fred_down):
        assert etf._get_10y_treasury_yield("2026-10-21") is None


def _fundamentals_with(holdings, per_holding, dgs10):
    ticker = MagicMock()
    ticker.info = {}
    with patch.object(etf.yf, "Ticker", return_value=ticker), \
         patch.object(etf, "get_etf_holdings_with_source", return_value=(holdings, "test source", [])), \
         patch.object(etf, "_get_holding_fundamentals", return_value=per_holding), \
         patch.object(etf, "_get_10y_treasury_yield", return_value=dgs10):
        return etf.get_etf_fundamentals("ZZETF", "2026-10-21")


@pytest.mark.parametrize("lang,erp_row,na", [
    ("en", "| **Equity Risk Premium (ERP)** | **N/A** |", "N/A"),
    ("zh-CN", "| **股权风险溢价 (ERP)** | **不可用** |", "不可用"),
])
def test_erp_is_unavailable_without_a_treasury_yield(lang, erp_row, na):
    holdings = [{"ticker": "AAA", "name": "Acme A", "weight": 0.6}, {"ticker": "BBB", "name": "Acme B", "weight": 0.4}]
    per_holding = {"trailing_pe": 20.0, "forward_pe": 16.0, "earnings_growth": 0.1, "market_cap": 1e9}
    data = _fundamentals_with(holdings, per_holding, dgs10=None)
    assert data["dgs10_treasury_yield"] is None
    assert data["equity_risk_premium"] is None
    text = etf.render_etf_fundamentals(data, output_language=lang)
    assert erp_row in text
    assert "4.05" not in text
    # nothing else the vendor did not supply is made up: fee and fund size stay unavailable
    assert data["expense_ratio"] is None and data["total_net_assets"] is None
    assert na in text


def test_valuation_is_unavailable_when_constituent_earnings_are_missing():
    holdings = [{"ticker": "AAA", "name": "Acme A", "weight": 1.0}]
    empty = {"trailing_pe": None, "forward_pe": None, "earnings_growth": None, "market_cap": None}
    data = _fundamentals_with(holdings, empty, dgs10=0.03)
    assert data["trailing_pe"] is None and data["forward_pe"] is None
    assert data["weighted_earnings_growth"] is None and data["forward_earnings_yield"] is None
    assert data["equity_risk_premium"] is None
    text = etf.render_etf_fundamentals(data, output_language="en")
    assert "None" not in text and "nan" not in text.lower()


def test_forward_pe_is_not_a_discount_on_trailing_pe():
    holdings = [{"ticker": "AAA", "name": "Acme A", "weight": 1.0}]
    trailing_only = {"trailing_pe": 20.0, "forward_pe": None, "earnings_growth": None, "market_cap": None}
    data = _fundamentals_with(holdings, trailing_only, dgs10=0.03)
    assert data["trailing_pe"] == pytest.approx(20.0)
    assert data["forward_pe"] is None


def test_sector_breakdown_is_empty_without_holdings_weight():
    assert etf._classify_sector_all_holdings([]) == {}
    assert etf._classify_sector_all_holdings([{"ticker": "AAA", "weight": 0.0}]) == {}


def _all_sources_down(monkeypatch, lang):
    monkeypatch.setattr(etf, "get_config", lambda: {"output_language": lang})
    monkeypatch.setattr(etf, "_get_sec_nport_filing", lambda *a, **k: None)
    monkeypatch.setattr(etf, "_fetch_ssga_spy_official_holdings", lambda *a, **k: None)
    monkeypatch.setattr(etf, "_fetch_invesco_qqq_official_holdings", lambda *a, **k: None)
    monkeypatch.setattr(etf.yf, "Ticker", lambda *a, **k: SimpleNamespace(funds_data=None))


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
@pytest.mark.parametrize("ticker", ["QQQ", "SPY", "ZZETF"])
def test_holdings_are_empty_and_unlabelled_when_every_source_fails(monkeypatch, lang, ticker):
    _all_sources_down(monkeypatch, lang)
    holdings, label, _warnings = etf.get_etf_holdings_with_source(ticker, "2026-10-21")
    assert holdings == []
    assert "Invesco" not in label and "官方" not in label
    assert not hasattr(etf, "_QQQ_FALLBACK_HOLDINGS_35")

    provenance = etf.get_etf_holdings_provenance(ticker, "2026-10-21")
    assert provenance["verified"] is False
    assert provenance["warnings"]
    assert provenance["holdings_file_date"] == "unknown"


def test_no_ranking_warning_when_one_stock_outweighs_another(monkeypatch):
    holdings = [{"ticker": "AAA", "weight": 0.03}, {"ticker": "BBB", "weight": 0.06}]
    monkeypatch.setattr(etf, "get_etf_holdings_with_source", lambda *a, **k: (holdings, "test source", []))
    monkeypatch.setattr(etf, "validate_cross_etf_holdings", lambda *a, **k: [])
    monkeypatch.setattr(etf, "_get_holding_fundamentals", lambda symbol: {})
    provenance = etf.get_etf_holdings_provenance("ZZETF", "2026-10-21")
    assert not any("Ranking" in w or "排序" in w for w in provenance["warnings"])


# --- compare mode (compare_flow.py) -----------------------------------------------------------


CASH = 0.0123 * HORIZON / 252.0
CLEAN_DEBATE = """
| 情景 | 概率 |
|---|---:|
| 牛市 Bull | 30% |
| 基准 Base | 50% |
| 熊市 Bear | 20% |

| 情景 | 资产 | 区间 | 中点 |
|---|---|---:|---:|
| 牛市 Bull | AAA | [+6.00%, +10.00%] | +8.00% |
| 基准 Base | AAA | [+1.00%, +3.00%] | +2.00% |
| 熊市 Bear | AAA | [-9.00%, -5.00%] | -7.00% |
"""


def test_debate_without_probabilities_or_ranges_leaves_the_ticker_unavailable():
    res = compare_flow.parse_and_compute_common_scenarios(
        "The debate never stated any scenario.", ["AAA"], {"AAA": 10.0}, cash_yield=CASH
    )
    assert res["probabilities"] == {"bull": None, "base": None, "bear": None}
    assert res["scenarios"]["AAA"]["status"] == "unavailable"
    assert res["scenarios"]["AAA"]["exp_return"] is None
    assert res["scenarios"]["AAA"]["reason"]
    blob = str(res) + res["table_markdown"]
    for invented in ("0.25", "0.5", "0.095", "0.135", "0.085", "0.08", "25%", "50%", "+9.5%", "+13.5%"):
        assert invented not in blob


def test_only_the_ticker_missing_from_the_debate_is_unavailable():
    res = compare_flow.parse_and_compute_common_scenarios(CLEAN_DEBATE, ["AAA", "ZZZ"], {}, cash_yield=CASH)
    assert res["scenarios"]["AAA"]["status"] == "ok"
    assert res["scenarios"]["AAA"]["exp_return"] == pytest.approx(0.3 * 0.08 + 0.5 * 0.02 + 0.2 * -0.07)
    assert res["scenarios"]["ZZZ"]["status"] == "unavailable"
    assert res["scenarios"]["ZZZ"]["exp_return"] is None
    assert "ZZZ" in res["table_markdown"]


def test_unavailable_cash_benchmark_is_not_replaced_by_a_number():
    res = compare_flow.parse_and_compute_common_scenarios(CLEAN_DEBATE, ["AAA"], {}, cash_yield=None)
    assert res["scenarios"]["Cash (DTB3)"]["status"] == "unavailable"
    assert res["scenarios"]["AAA"]["exp_return"] is not None
    assert res["scenarios"]["AAA"]["excess_return"] is None


def test_compare_cash_yield_comes_from_the_dtb3_source():
    fake = {"series": "FRED DTB3", "annual_yield": 0.0123, "horizon_yield": CASH, "as_of": "2026-10-20"}
    with patch.object(compare_flow, "_get_dtb3_rate", return_value=fake) as mocked:
        cash, series = compare_flow._cash_yield_for_horizon("2026-10-21", {"evaluation_horizon_days": HORIZON})
    mocked.assert_called_once_with("2026-10-21", HORIZON)
    assert cash == pytest.approx(0.0123 * HORIZON / 252)
    assert series == "FRED DTB3"

    res = compare_flow.parse_and_compute_common_scenarios(CLEAN_DEBATE, ["AAA"], {}, cash_yield=cash)
    assert res["scenarios"]["Cash (DTB3)"]["exp_return"] == pytest.approx(CASH)
    assert res["scenarios"]["AAA"]["excess_return"] == pytest.approx(res["scenarios"]["AAA"]["exp_return"] - CASH)


def test_compare_cash_yield_is_none_when_fred_is_down():
    with patch("tradingagents.dataflows.vendors.fred._request", _fred_down):
        cash, series = compare_flow._cash_yield_for_horizon("2026-10-21", {"evaluation_horizon_days": HORIZON})
    assert cash is None
    assert series.startswith("unavailable")


def _frame(close):
    return pd.DataFrame({"Date": ["2026-10-20"], "Close": [close]})


def test_ticker_without_any_price_leaves_the_comparison_with_its_reason():
    def fake_load(tkr, _date):
        if tkr == "AAA":
            return _frame(10.0)
        raise RuntimeError("provider down")

    def fake_ref(tkr, _date):
        return SimpleNamespace(price=55.5 if tkr == "BBB" else None)

    with patch.object(compare_flow, "load_ohlcv", fake_load), patch.object(compare_flow, "get_reference_price", fake_ref):
        prices, frames, excluded = compare_flow._resolve_reference_prices(["AAA", "BBB", "CCC"], "2026-10-21")

    assert prices == {"AAA": 10.0, "BBB": 55.5}  # BBB recovered through the second source
    assert set(frames) == {"AAA"}
    assert set(excluded) == {"CCC"}
    section = compare_flow._render_excluded_tickers(excluded, is_en=True)
    assert "CCC" in section and "RuntimeError" in section
    assert "769.05" not in section and "717.63" not in section
    assert compare_flow._render_excluded_tickers({}, is_en=True) == ""


def test_run_stops_when_fewer_than_two_tickers_have_a_price():
    with patch.object(compare_flow, "set_config"), \
         patch.object(compare_flow, "create_tier_client", return_value=MagicMock()), \
         patch.object(compare_flow, "_resolve_reference_prices", return_value=({"AAA": 1.0}, {}, {"BBB": "no price"})), \
         pytest.raises(ValueError, match="BBB"):
        compare_flow.run_compare_analysis(["AAA", "BBB"], "2026-10-21", config={})


@pytest.mark.parametrize("order", [
    {"ticker": "AAA", "action": "PENDING BUY", "shares": 1, "conditions": [
        {"indicator": "Close", "operator": ">=", "threshold": 12.0, "description": "breakout"}]},
    {"ticker": "AAA", "action": "PENDING BUY", "shares": 1, "earliest_execution_date": "2026-11-02"},
    {"ticker": "AAA", "action": "PENDING BUY", "shares": 1, "earliest_execution_date": "2026-11-02",
     "conditions": ["close above resistance"]},
    {"ticker": "AAA", "action": "PENDING BUY", "shares": 1, "earliest_execution_date": "TBD",
     "conditions": [{"indicator": "Close", "operator": ">=", "threshold": 12.0}]},
    None,
    {"ticker": "AAA", "action": "BUY"},
    {"ticker": "AAA", "action": "PENDING BUY", "shares": 0, "earliest_execution_date": "2026-11-02",
     "conditions": [{"indicator": "Close", "operator": ">=", "threshold": 12.0}]},
    {"ticker": "AAA", "action": "BUY", "shares": "many"},
    {"ticker": "AAA", "action": "BUY", "quantity": -2},
])
def test_pending_order_without_date_or_condition_becomes_hold(order):
    result = compare_flow._resolve_pm_order(order, 1, is_en=True)
    assert result["action"] == "HOLD"
    assert result["quantity"] == 0.0
    assert result["earliest_date"] is None and result["conditions"] == []
    assert result["downgrade_reason"]
    blob = str(result)
    for invented in ("772.0", "730.0", "2026-10-30", "2026-11-19"):
        assert invented not in blob


def test_order_without_shares_says_so_in_the_reason():
    result = compare_flow._resolve_pm_order({"ticker": "AAA", "action": "BUY"}, 1, is_en=True)
    assert result["action"] == "HOLD" and "share" in result["downgrade_reason"]


@pytest.mark.parametrize("priority", ["high", None, [1]])
def test_unusable_priority_falls_back_to_the_ticker_position(priority):
    order = {"action": "BUY", "shares": 1, "priority": priority}
    result = compare_flow._resolve_pm_order(order, 3, is_en=True)
    assert result["action"] == "BUY" and result["priority"] == 3


def test_complete_pending_order_is_kept_as_the_pm_wrote_it():
    cond = {"indicator": "Close", "operator": ">=", "threshold": 12.5, "description": "breakout"}
    order = {"ticker": "AAA", "action": "PENDING BUY", "shares": 2, "priority": 2,
             "earliest_execution_date": "2026-11-02", "mutex_rule": "cancel if BBB fills", "conditions": [cond]}
    result = compare_flow._resolve_pm_order(order, 1, is_en=True)
    assert (result["action"], result["quantity"], result["priority"]) == ("PENDING", 2.0, 2)
    assert result["earliest_date"] == "2026-11-02"
    assert result["conditions"] == [cond]
    assert result["mutex_rule"] == "cancel if BBB fills"
    assert result["downgrade_reason"] is None


def test_priority_defaults_to_the_order_the_tickers_were_given_in():
    cond = {"indicator": "Close", "operator": ">=", "threshold": 12.5}
    order = {"action": "PENDING", "earliest_execution_date": "2026-11-02", "conditions": [cond]}
    first = compare_flow._resolve_pm_order(order, 1, is_en=True)
    third = compare_flow._resolve_pm_order(order, 3, is_en=True)
    assert (first["priority"], third["priority"]) == (1, 3)
    assert "Primary" in first["mutex_rule"] and "higher-priority" in third["mutex_rule"]


def _matrix(valuation, holdings=None, cash_yield=CASH):
    scenarios = {"scenarios": {"AAA": {"exp_return": 0.02}, "BBB": {"exp_return": 0.03}}}
    with patch.object(compare_flow, "get_etf_holdings", return_value=holdings if holdings is not None else [{"ticker": "NVDA", "weight": 0.2}]):
        return compare_flow.compute_joint_candidate_exposure_matrix(
            ["AAA", "BBB"], valuation, {"AAA": 100.0, "BBB": 200.0}, scenarios, "2026-10-21", cash_yield=cash_yield,
            output_language="en",
        )


@pytest.mark.parametrize("valuation", [
    {},
    {"total_assets": None, "semiconductor_weight": None, "technology_weight": None},
    {"total_assets": 10000.0, "semiconductor_weight": None, "technology_weight": 0.2},
])
def test_exposure_matrix_is_unavailable_without_a_portfolio_valuation(valuation):
    matrix = _matrix(valuation)
    assert matrix["available"] is False
    assert matrix["rows"] == [] and matrix["pre_semi"] is None and matrix["pre_tech"] is None
    for default in ("100,000", "100000", "13.51", "21.24"):
        assert default not in matrix["table_markdown"]


def test_exposure_matrix_is_unavailable_when_an_etf_has_no_holdings():
    valuation = {"total_assets": 10000.0, "semiconductor_weight": 0.1, "technology_weight": 0.2}
    matrix = _matrix(valuation, holdings=[])
    assert matrix["available"] is False
    assert "AAA" in matrix["reason"]


def test_exposure_matrix_keeps_a_genuine_zero_weight_and_blanks_cash_cells_without_cash_yield():
    valuation = {"total_assets": 10000.0, "semiconductor_weight": 0.0, "technology_weight": 0.0}
    matrix = _matrix(valuation, cash_yield=None)
    assert matrix["available"] is True
    assert matrix["pre_semi"] == 0.0  # 0.0 is a real weight, not "missing"
    assert all(r["excess_cash"] == "N/A" for r in matrix["rows"] if "Cash" in r["option"])
    assert [r["priority"] for r in matrix["rows"][1:]] == ["1", "2", "3"]


def test_historical_qqq_holdings_stops_at_sec_nport_without_falling_back_to_mirror(monkeypatch):
    """Historical runs without point-in-time SEC N-PORT filings must not fall back to the live mirror."""
    monkeypatch.setattr(etf, "get_config", lambda: {"output_language": "en"})
    monkeypatch.setattr(etf, "_get_sec_nport_filing", lambda *a, **k: None)

    def _forbid(*args, **kwargs):
        raise AssertionError("Historical QQQ run must not fall back to live mirror or yfinance")

    monkeypatch.setattr(etf, "_fetch_invesco_qqq_official_holdings", _forbid)
    monkeypatch.setattr(etf.yf, "Ticker", _forbid)

    holdings, label, _warnings = etf.get_etf_holdings_with_source("QQQ", "2025-01-15")
    assert holdings == []
    assert "SEC N-PORT" in label
    assert "Official" not in label and "官方" not in label


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
def test_qqq_mirror_labels_third_party_source_and_does_not_fabricate_as_of_date(
    monkeypatch, tmp_path, lang
):
    """When mirror metadata fails, holdings must be labelled as a third-party mirror with unverified date."""
    monkeypatch.setattr(etf, "get_config", lambda: {"output_language": lang})
    monkeypatch.setattr(etf, "_get_cache_dir", lambda: tmp_path)

    class _Resp:
        def __init__(self, status_code, payload=None):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    def _fake_get(url, **kwargs):
        if url.endswith("meta.json"):
            return _Resp(503)
        return _Resp(
            200,
            {"rows": [{"Ticker": "AAA", "Name": "Acme Corp", "Weight": "10.0"}]},
        )

    monkeypatch.setattr(etf.requests, "get", _fake_get)
    result = etf._fetch_invesco_qqq_official_holdings("2099-01-15")
    assert result is not None
    assert result["as_of"] is None
    assert "2099-01-15" not in result["source_label"]
    assert "Official" not in result["source_label"] and "官方" not in result["source_label"]
    if lang == "en":
        assert "Third-Party Mirror" in result["source_label"]
        assert "date unverified" in result["source_label"]
    else:
        assert "第三方镜像" in result["source_label"]
        assert "日期未核实" in result["source_label"]


def test_qqq_mirror_metadata_timeout_or_bad_json_still_fetches_holdings(monkeypatch, tmp_path):
    """A timeout or invalid JSON on meta.json must not discard usable holdings from the mirror."""
    import requests

    monkeypatch.setattr(etf, "get_config", lambda: {"output_language": "en"})
    monkeypatch.setattr(etf, "_get_cache_dir", lambda: tmp_path)

    class _GoodHoldings:
        status_code = 200

        def json(self):
            return {"rows": [{"Ticker": "AAA", "Name": "Acme Corp", "Weight": "10.0"}]}

    class _BadJsonMeta:
        status_code = 200

        def json(self):
            raise ValueError("not valid json")

    for meta_behavior in ("timeout", "bad_json"):
        def _fake_get(url, mode=meta_behavior, **kwargs):
            if url.endswith("meta.json"):
                if mode == "timeout":
                    raise requests.Timeout("meta timed out")
                return _BadJsonMeta()
            return _GoodHoldings()

        monkeypatch.setattr(etf.requests, "get", _fake_get)
        result = etf._fetch_invesco_qqq_official_holdings("2099-01-15")
        assert result is not None
        assert len(result["holdings"]) == 1
        assert result["as_of"] is None
        assert "date unverified" in result["source_label"]
        assert "2099-01-15" not in result["source_label"]
        # Clean cache file between iterations
        for p in tmp_path.glob("*.json"):
            p.unlink()


def test_undated_holdings_provenance_propagates_unknown_date_to_report(monkeypatch):
    """Undated holdings sources must report holdings_file_date='unknown', never the analysis date."""
    from tradingagents.agents.managers.research_manager import etf_holdings_cross_check

    monkeypatch.setattr(etf, "get_config", lambda: {"output_language": "zh-CN"})
    monkeypatch.setattr(
        etf,
        "get_etf_holdings_with_source",
        lambda *a, **k: (
            [{"ticker": "AAA", "weight": 0.10}],
            "第三方镜像 (daggerok/Invesco GitHub Pages，QQQ，日期未核实)",
            [],
        ),
    )
    monkeypatch.setattr(etf, "validate_cross_etf_holdings", lambda *a, **k: [])
    monkeypatch.setattr(etf, "_get_holding_fundamentals", lambda *a, **k: {})
    monkeypatch.setattr(etf, "validate_top_holdings_market_cap_ratio", lambda *a, **k: [])

    prov = etf.get_etf_holdings_provenance("QQQ", "2099-01-15")
    assert prov["holdings_file_date"] == "unknown"

    report_block = etf_holdings_cross_check("QQQ", "2099-01-15", "")
    assert "持仓文件日期: unknown" in report_block
    assert "2099-01-15" not in report_block


@pytest.mark.parametrize("ticker", ["SPY", "QQQ"])
def test_historical_cross_etf_validation_uses_sec_nport_and_never_calls_live_feeds(
    monkeypatch, ticker
):
    """Historical cross-ETF contamination checks must use SEC N-PORT only, never live feeds."""
    nport_calls: list[tuple[str, str]] = []

    def _fake_nport(other, as_of):
        nport_calls.append((other, as_of))
        return None

    def _forbid(*args, **kwargs):
        raise AssertionError("Historical cross-ETF check must not call live SSGA/QQQ feeds")

    monkeypatch.setattr(etf, "_get_sec_nport_filing", _fake_nport)
    monkeypatch.setattr(etf, "_fetch_ssga_spy_official_holdings", _forbid)
    monkeypatch.setattr(etf, "_fetch_invesco_qqq_official_holdings", _forbid)

    sample = [
        {"ticker": "AAPL", "weight": 0.08},
        {"ticker": "MSFT", "weight": 0.07},
        {"ticker": "NVDA", "weight": 0.06},
    ]
    warnings = etf.validate_cross_etf_holdings(ticker, sample, "2025-01-15", output_language="en")
    assert warnings == []
    expected_other = "QQQ" if ticker == "SPY" else "SPY"
    assert nport_calls == [(expected_other, "2025-01-15")]


@pytest.mark.parametrize("ticker", ["SPY", "QQQ"])
def test_historical_etf_report_ignores_live_yahoo_market_caps(monkeypatch, ticker):
    """Changing live Yahoo market caps must never alter historical ETF provenance or report verification."""
    from tradingagents.agents.managers.research_manager import etf_holdings_cross_check

    monkeypatch.setattr(etf, "get_config", lambda: {"output_language": "zh-CN"})

    sec_holdings = [
        {"ticker": "AAPL", "name": "Apple Inc.", "weight": 0.085, "val_usd": 85_000_000.0},
        {"ticker": "MSFT", "name": "Microsoft Corp", "weight": 0.078, "val_usd": 78_000_000.0},
        {"ticker": "NVDA", "name": "NVIDIA Corp", "weight": 0.072, "val_usd": 72_000_000.0},
        {"ticker": "AMZN", "name": "Amazon.com Inc", "weight": 0.055, "val_usd": 55_000_000.0},
        {"ticker": "META", "name": "Meta Platforms", "weight": 0.045, "val_usd": 45_000_000.0},
        {"ticker": "AVGO", "name": "Broadcom Inc", "weight": 0.042, "val_usd": 42_000_000.0},
        {"ticker": "GOOGL", "name": "Alphabet Inc A", "weight": 0.036, "val_usd": 36_000_000.0},
        {"ticker": "GOOG", "name": "Alphabet Inc C", "weight": 0.034, "val_usd": 34_000_000.0},
        {"ticker": "TSLA", "name": "Tesla Inc", "weight": 0.031, "val_usd": 31_000_000.0},
        {"ticker": "COST", "name": "Costco", "weight": 0.025, "val_usd": 25_000_000.0},
    ]

    def _fake_nport(tkr, as_of):
        if tkr == ticker:
            return {
                "filing_form": "NPORT-P",
                "filing_date": "2024-11-25",
                "report_date": "2024-09-30",
                "filing_lag_days": 51,
                "report_lag_days": 107,
                "holdings": sec_holdings,
            }
        return None

    yahoo_calls: list[str] = []

    def _forbid_live_fundamentals(sym):
        yahoo_calls.append(sym)
        raise AssertionError("Historical ETF provenance must not call live Yahoo _get_holding_fundamentals")

    monkeypatch.setattr(etf, "_get_sec_nport_filing", _fake_nport)
    monkeypatch.setattr(etf, "_get_holding_fundamentals", _forbid_live_fundamentals)
    monkeypatch.setattr(etf.yf, "Ticker", _forbid_live_fundamentals)

    prov = etf.get_etf_holdings_provenance(ticker, "2025-01-15")
    report_line = etf_holdings_cross_check(ticker, "2025-01-15", "")

    assert yahoo_calls == []
    assert prov["verified"] is True
    assert prov["warnings"] == []
    assert prov["holdings_file_date"] == "2024-09-30"
    assert "已核验" in report_line
    assert "持仓文件日期: 2024-09-30" in report_line

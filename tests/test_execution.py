import pytest

from tradingagents.execution import resolve_order


@pytest.mark.unit
def test_underweight_one_share_rounds_partial_reduction_to_hold():
    order = resolve_order("Underweight", 1, target_delta_pct=-0.25)
    assert order.action == "HOLD"
    assert order.order_quantity == 0
    assert order.rounding_affected is True
    assert "delta -0.25" in order.explanation


@pytest.mark.unit
def test_zero_holdings_sell_is_no_trade_not_sell():
    order = resolve_order("Sell", 0)
    assert order.action == "NO_TRADE"
    assert order.order_quantity == 0


@pytest.mark.unit
def test_two_shares_reduced_by_half_sells_one():
    order = resolve_order("Underweight", 2, target_delta_pct=-0.5)
    assert order.action == "SELL"
    assert order.order_quantity == -1
    assert order.position_after == 1


@pytest.mark.unit
def test_fractional_execution_preserves_partial_target():
    order = resolve_order(
        "Underweight", 1, target_delta_pct=-0.25,
        config={"allow_fractional": True},
    )
    assert order.action == "SELL"
    assert order.order_quantity == -0.25
    assert order.position_after == 0.75


@pytest.mark.unit
def test_short_requires_both_config_and_explicit_thesis():
    no_thesis = resolve_order("Sell", 0, target_shares=-1,
                              config={"allow_short": True})
    explicit = resolve_order("Sell", 0, target_shares=-1, short_thesis=True,
                             config={"allow_short": True})
    assert no_thesis.action == "NO_TRADE"
    assert explicit.action == "SHORT"
    assert explicit.position_after == -1


@pytest.mark.parametrize("rating", ["Sell", "Underweight"])
def test_flat_bearish_rating_cannot_create_a_long_even_with_inconsistent_target(rating):
    order = resolve_order(rating, 0, target_shares=2)
    assert order.action == 'NO_TRADE' and order.order_quantity == 0


@pytest.mark.parametrize('mode,quantity', [('nearest', 0), ('floor', 0), ('ceil', -1)])
def test_signed_delta_rounding_modes(mode, quantity):
    order = resolve_order('Underweight', 2, target_shares=1.75, config={'rounding':mode})
    assert order.order_quantity == quantity


def test_nonfinite_target_is_rejected():
    with pytest.raises(ValueError):
        resolve_order('Buy', 1, target_shares=float('nan'))

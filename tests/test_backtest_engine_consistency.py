"""backtest_daily_evolving 与 backtest_quick_daily 的回归一致性测试。"""

from datetime import date, timedelta

import numpy as np
import polars as pl

from alpha_factory.evaluation.backtest.daily_evolving import backtest_daily_evolving
from alpha_factory.evaluation.backtest.quick_daily import backtest_quick_daily
from alpha_factory.utils.schema import F

_PARAMS = dict(
    factor_col="factor",
    n_buy=2,
    sell_rank=4,
    cost_rate=0.001,
    exec_price=F.VWAP,
)


def _make_df(n_days: int, with_edge_events: bool) -> pl.DataFrame:
    rows = []
    start = date(2024, 1, 2)
    for i in range(n_days):
        d = start + timedelta(days=i)
        for j, asset in enumerate(["A", "B", "C", "D", "E", "F"]):
            px = 10.0 + 0.35 * i + 0.2 * j
            rows.append(
                {
                    F.DATE: d,
                    F.ASSET: asset,
                    F.CLOSE: px,
                    F.VWAP: px,
                    # 每日因子值互不相同，避免 rank(random) 的随机平局影响一致性
                    "factor": float((j * 7 + i * 3) % 6) + (j + i) / 100.0,
                    F.IS_SUSPENDED: with_edge_events
                    and ((i == 3 and j == 0) or (i == 8 and j == 2)),
                    F.IS_UP_LIMIT: with_edge_events and i == 4 and j == 1,
                    F.IS_DOWN_LIMIT: with_edge_events and i == 9 and j == 3,
                    F.POOL_MASK: not (
                        with_edge_events
                        and (i == 5 and j == 4 or i == 10 and j in (0, 2))
                    ),
                }
            )
    return pl.DataFrame(rows)


def _assert_engines_match(df: pl.DataFrame) -> None:
    evolving = backtest_daily_evolving(df_input=df, **_PARAMS)
    quick = backtest_quick_daily(df_input=df, **_PARAMS)

    daily_a = evolving["daily_results"]
    daily_b = quick["daily_results"]
    assert daily_a[F.DATE].to_list() == daily_b[F.DATE].to_list()

    nav_a = daily_a["NAV"].to_numpy()
    nav_b = daily_b["NAV"].to_numpy()
    np.testing.assert_allclose(nav_a, nav_b, rtol=1e-8, atol=1e-10)
    assert len(evolving["trade_details"]) == len(quick["trade_details"])


def test_engines_match_on_plain_days() -> None:
    _assert_engines_match(_make_df(n_days=12, with_edge_events=False))


def test_engines_match_with_suspension_limit_and_pool_mask() -> None:
    df = _make_df(n_days=15, with_edge_events=True)
    _assert_engines_match(df)
    # 确认边界事件确实参与了回测（发生过因涨停/停牌无法买入而产生的持仓变化）
    evolving = backtest_daily_evolving(df_input=df, **_PARAMS)
    counts = evolving["daily_results"]["COUNT"].to_list()
    assert min(counts) < _PARAMS["n_buy"]

import numpy as np
import pandas as pd

from option_visualizer.contracts import Barrier, Cash, Forward, Option
from option_visualizer.desk import Desk
from option_visualizer.market import MarketData

DATES = pd.bdate_range("2025-01-01", periods=5)
MATURITY = DATES[-1]


def calc_random_paths(n_paths: int = 500) -> np.ndarray:
    generator = np.random.default_rng(7)
    return 100.0 * np.exp(np.cumsum(generator.normal(0.0, 0.1, size=(n_paths, len(DATES))), axis=1))


def test_put_call_parity() -> None:
    prices = calc_random_paths()
    call = Option(kind="call", strike=100, maturity=MATURITY).calc_payoff(prices=prices, dates=DATES)
    put = Option(kind="put", strike=100, maturity=MATURITY).calc_payoff(prices=prices, dates=DATES)
    forward = Forward(strike=100, maturity=MATURITY).calc_payoff(prices=prices, dates=DATES)
    assert np.allclose(call - put, forward)


def test_knock_in_plus_knock_out_is_vanilla() -> None:
    prices = calc_random_paths()
    vanilla = Option(kind="put", strike=100, maturity=MATURITY)
    knock_in = Option(kind="put", strike=100, maturity=MATURITY, barriers=[Barrier(level=85, direction="down", knock="in")])
    knock_out = Option(kind="put", strike=100, maturity=MATURITY, barriers=[Barrier(level=85, direction="down", knock="out")])

    total = knock_in.calc_payoff(prices=prices, dates=DATES) + knock_out.calc_payoff(prices=prices, dates=DATES)
    assert np.allclose(total, vanilla.calc_payoff(prices=prices, dates=DATES))


def test_discrete_barrier_ignores_other_dates() -> None:
    prices = np.array([[100.0, 80.0, 100.0, 100.0, 100.0]])
    barrier = Barrier(level=85, direction="down", knock="in", dates=DATES[2:])
    cash = Cash(amount=1.0, payment_date=MATURITY, barriers=[barrier])
    assert cash.calc_payoff(prices=prices, dates=DATES)[0] == 0.0


def test_digital_is_tight_call_spread() -> None:
    digital = Desk(tick=0.01).build_digital(strike=100, maturity=MATURITY, amount=5.0)
    final_levels = np.array([90.0, 99.99, 99.995, 100.0, 120.0])
    prices = np.tile(final_levels[:, None], (1, len(DATES)))

    payoff = digital.calc_payoff(prices=prices, dates=DATES)
    assert np.allclose(payoff, [0.0, 0.0, 2.5, 5.0, 5.0])


def test_barrier_reverse_convertible() -> None:
    brc = Desk().build_barrier_reverse_convertible(
        notional=100, strike=100, barrier=70, coupon=0.08, maturity=MATURITY
    )
    no_knock_in = np.array([[100.0, 90.0, 75.0, 80.0, 80.0]])
    knock_in = np.array([[100.0, 90.0, 65.0, 80.0, 80.0]])

    assert np.isclose(brc.calc_payoff(prices=no_knock_in, dates=DATES)[0], 108.0)
    assert np.isclose(brc.calc_payoff(prices=knock_in, dates=DATES)[0], 108.0 - 20.0)


def test_autocallable_paths() -> None:
    observations = DATES[[2, 3, 4]]
    autocall = Desk().build_autocallable(
        notional=100, strike=100, autocall_level=105, knock_in_level=70,
        coupon=0.02, observation_dates=observations,
    )
    paths = {
        "called on 1st observation": ([100, 100, 110, 50, 50], 102.0),
        "called on 2nd observation": ([100, 100, 100, 106, 50], 104.0),
        "called at maturity": ([100, 100, 100, 100, 105], 106.0),
        "not called, no knock-in": ([100, 100, 90, 80, 95], 100.0),
        "not called, knocked in": ([100, 60, 90, 80, 80], 80.0),
    }

    for name, (path, expected) in paths.items():
        payoff = autocall.calc_payoff(prices=np.array([path], dtype=float), dates=DATES)[0]
        assert np.isclose(payoff, expected), f"{name}: got {payoff}, expected {expected}"


def test_gbm_path_is_repeatable() -> None:
    market = MarketData()
    first = market.calc_gbm_path(start_level=100, start_date="2025-01-01", n_days=50, seed=1)
    second = market.calc_gbm_path(start_level=100, start_date="2025-01-01", n_days=50, seed=1)
    assert first.iloc[0] == 100 and first.equals(second)

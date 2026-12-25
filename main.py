import sys

import pandas as pd

from option_visualizer.contracts import Product
from option_visualizer.desk import Desk
from option_visualizer.market import MarketData
from option_visualizer.player import Player


def build_product(name: str, series: pd.Series) -> Product:
    """
    This function builds one of the demo products on the dates of the series.

    Parameters
    ----------
    name : str
        'autocall', 'brc', 'call' or 'digital'.
    series : pd.Series
        Price series; its first value is the initial fixing.

    Returns
    -------
    Product
        Demo product.
    """
    desk = Desk(tick=0.01)
    initial_fixing = series.iloc[0]
    maturity = series.index[252]

    products = {
        "autocall": lambda: desk.build_autocallable(
            notional=100, strike=initial_fixing, autocall_level=initial_fixing,
            knock_in_level=0.7 * initial_fixing, coupon=0.025,
            observation_dates=series.index[[63, 126, 189, 252]],
        ),
        "brc": lambda: desk.build_barrier_reverse_convertible(
            notional=100, strike=initial_fixing, barrier=0.7 * initial_fixing,
            coupon=0.08, maturity=maturity,
        ),
        "call": lambda: desk.build_vanilla(kind="call", strike=initial_fixing, maturity=maturity),
        "digital": lambda: desk.build_digital(strike=initial_fixing, maturity=maturity, amount=10),
    }

    if name not in products:
        raise ValueError(f"|Demo Error| Unknown product '{name}', choose from {list(products)}")

    return products[name]()


if __name__ == "__main__":
    product_name = sys.argv[1] if len(sys.argv) > 1 else "autocall"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 4

    series = MarketData().calc_gbm_path(
        start_level=100, start_date="2025-01-02", n_days=273, volatility=0.3, seed=seed
    )
    product = build_product(name=product_name, series=series)
    Player(product=product, series=series).show()

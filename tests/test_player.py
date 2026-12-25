import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from option_visualizer.desk import Desk  # noqa: E402
from option_visualizer.market import MarketData  # noqa: E402
from option_visualizer.player import Player  # noqa: E402


def test_player_ends_on_realised_payoff(tmp_path) -> None:
    series = MarketData().calc_gbm_path(start_level=100, start_date="2025-01-02", n_days=80, seed=5)
    product = Desk().build_autocallable(
        notional=100, strike=100, autocall_level=100, knock_in_level=70,
        coupon=0.02, observation_dates=series.index[[20, 40, 60]],
    )
    player = Player(product=product, series=series, grid_size=51)
    realised = product.calc_payoff(prices=series.to_numpy(), dates=series.index)[0]

    assert np.isclose(player.flat_payoffs[-1], realised)
    assert np.isclose(player.cash_received[-1], realised)
    assert np.allclose(player.profiles[-1], realised)

    assert list(player.key_dates) == [0, 20, 40, 60]
    assert player.key_dates[40] == ["call 100", "obs up-and-out 100"]
    assert player.key_dates[60] == ["call 100", "cash 100", "put 100"]

    player.save_frame(position=30, file_name=str(tmp_path / "frame.png"))
    assert (tmp_path / "frame.png").exists()

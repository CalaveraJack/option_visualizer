from pathlib import Path

import numpy as np
import pandas as pd


class MarketData:
    """
    This class is used to provide the time series a product is run over: simulated or loaded from a CSV.
    """

    def calc_gbm_path(
        self,
        start_level: float,
        start_date: str | pd.Timestamp,
        n_days: int,
        drift: float = 0.0,
        volatility: float = 0.25,
        seed: int | None = None,
    ) -> pd.Series:
        """
        This method of class MarketData simulates one geometric Brownian motion path on business days.

        Parameters
        ----------
        start_level : float
            Level on the start date.
        start_date : str | pd.Timestamp
            First date of the series.
        n_days : int
            Number of business days, start date included.
        drift : float
            Annual drift.
        volatility : float
            Annual volatility.
        seed : int | None
            Seed of the random generator, for repeatable paths.

        Returns
        -------
        pd.Series
            Price series indexed by business date.
        """
        dates = pd.bdate_range(start=start_date, periods=n_days)
        dt = 1.0 / 252.0

        generator = np.random.default_rng(seed)
        shocks = generator.standard_normal(n_days - 1)
        log_returns = (drift - 0.5 * volatility**2) * dt + volatility * np.sqrt(dt) * shocks

        levels = start_level * np.exp(np.concatenate([[0.0], np.cumsum(log_returns)]))
        return pd.Series(levels, index=dates, name="Underlying")

    def load_csv(
        self,
        file_path: str | Path,
        column: str,
        date_column: str = "Date",
    ) -> pd.Series:
        """
        This method of class MarketData loads one price column from a CSV file.

        Parameters
        ----------
        file_path : str | Path
            Path to the CSV file.
        column : str
            Name of the price column.
        date_column : str
            Name of the date column.

        Returns
        -------
        pd.Series
            Price series indexed by date, sorted.
        """
        prices = pd.read_csv(file_path, parse_dates=[date_column]).set_index(date_column).sort_index()

        if column not in prices.columns:
            raise ValueError(f"|Missing Data Error| Column '{column}' not in {file_path}")

        return prices[column].astype(float).dropna()

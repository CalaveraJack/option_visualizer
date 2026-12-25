import numpy as np
import pandas as pd


class Barrier:
    """
    This class is used to describe a barrier that switches a contract on (knock-in) or off (knock-out)
    when the series crosses its level on the monitoring dates.
    """

    def __init__(
        self,
        level: float,
        direction: str,
        knock: str,
        dates: list | pd.DatetimeIndex | None = None,
    ) -> None:
        if direction not in ("up", "down"):
            raise ValueError(f"|Barrier Error| direction must be 'up' or 'down', got '{direction}'")
        if knock not in ("in", "out"):
            raise ValueError(f"|Barrier Error| knock must be 'in' or 'out', got '{knock}'")

        self.level = float(level)
        self.direction = direction
        self.knock = knock
        self.dates = None if dates is None else pd.DatetimeIndex(dates)

    def calc_monitoring_mask(self, dates: pd.DatetimeIndex, until: pd.Timestamp) -> np.ndarray:
        """
        This method of class Barrier determines which dates of the series are monitored.

        Parameters
        ----------
        dates : pd.DatetimeIndex
            Dates of the series.
        until : pd.Timestamp
            Payment date of the contract carrying the barrier; no monitoring after it.

        Returns
        -------
        np.ndarray
            Boolean mask over the dates. Without explicit dates, every date up to `until` is monitored.
        """
        if self.dates is None:
            return np.asarray(dates <= until)

        missing_dates = self.dates.difference(dates)
        if len(missing_dates) > 0:
            raise ValueError(
                f"|Barrier Error| Monitoring dates not in the series: {list(missing_dates.date)}"
            )

        return np.asarray(dates.isin(self.dates) & (dates <= until))

    def calc_hit_flags(
        self,
        prices: np.ndarray,
        dates: pd.DatetimeIndex,
        until: pd.Timestamp,
    ) -> np.ndarray:
        """
        This method of class Barrier tracks, date by date, whether the barrier has been hit so far.

        Parameters
        ----------
        prices : np.ndarray
            Price paths with shape (n_paths, n_dates).
        dates : pd.DatetimeIndex
            Dates of the series.
        until : pd.Timestamp
            Payment date of the contract carrying the barrier.

        Returns
        -------
        np.ndarray
            Boolean array (n_paths, n_dates): True from the first monitored crossing onwards.
        """
        mask = self.calc_monitoring_mask(dates=dates, until=until)

        if self.direction == "up":
            crossed = prices >= self.level
        else:
            crossed = prices <= self.level

        hit_flags = np.logical_or.accumulate(crossed & mask, axis=1)
        return hit_flags

    def calc_label(self) -> str:
        """
        This method of class Barrier returns a short readable name of the barrier.

        Parameters
        ----------
        None

        Returns
        -------
        str
            Label such as 'down-and-in 70'.
        """
        return f"{self.direction}-and-{self.knock} {self.level:g}"


class Contract:
    """
    This class is used as the common base of the three traded atoms (Cash, Forward, Option).
    A contract pays one amount on its payment date, provided its barriers leave it alive.
    """

    def __init__(self, payment_date: str | pd.Timestamp, barriers: list[Barrier] | None = None) -> None:
        self.payment_date = pd.Timestamp(payment_date)
        self.barriers = list(barriers) if barriers is not None else []

    def calc_amount(self, spot: np.ndarray) -> np.ndarray:
        """
        This method of class Contract returns the amount paid for a given spot on the payment date.

        Parameters
        ----------
        spot : np.ndarray
            Spot on the payment date, one value per path.

        Returns
        -------
        np.ndarray
            Amount per path, before barriers.
        """
        raise NotImplementedError("|Contract Error| calc_amount() is defined by each atom")

    def calc_alive(self, prices: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        This method of class Contract determines per path whether the barriers leave the contract alive.

        Parameters
        ----------
        prices : np.ndarray
            Price paths with shape (n_paths, n_dates).
        dates : pd.DatetimeIndex
            Dates of the series.

        Returns
        -------
        np.ndarray
            Boolean per path: all knock-in barriers hit and no knock-out barrier hit.
        """
        alive = np.ones(prices.shape[0], dtype=bool)

        for barrier in self.barriers:
            hit = barrier.calc_hit_flags(prices=prices, dates=dates, until=self.payment_date)[:, -1]
            alive &= hit if barrier.knock == "in" else ~hit

        return alive

    def calc_payoff(self, prices: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        This method of class Contract runs the contract over price paths and returns its payoff.

        Parameters
        ----------
        prices : np.ndarray
            Price paths with shape (n_paths, n_dates).
        dates : pd.DatetimeIndex
            Dates of the series; must contain the payment date.

        Returns
        -------
        np.ndarray
            Payoff per path, paid on the payment date.
        """
        if self.payment_date not in dates:
            raise ValueError(
                f"|Schedule Error| Payment date {self.payment_date.date()} not in the series"
            )

        column = dates.get_loc(self.payment_date)
        amount = self.calc_amount(spot=prices[:, column])
        alive = self.calc_alive(prices=prices, dates=dates)

        payoff = np.where(alive, amount, 0.0)
        return payoff


class Cash(Contract):
    """
    This class is used to describe a fixed cash amount paid on a date (bond redemption, coupon).
    """

    def __init__(
        self,
        amount: float,
        payment_date: str | pd.Timestamp,
        barriers: list[Barrier] | None = None,
    ) -> None:
        super().__init__(payment_date=payment_date, barriers=barriers)
        self.amount = float(amount)

    def calc_amount(self, spot: np.ndarray) -> np.ndarray:
        return np.full_like(spot, self.amount, dtype=float)


class Forward(Contract):
    """
    This class is used to describe a forward (or future) paying spot minus strike at maturity.
    A forward with strike 0 delivers the underlying itself.
    """

    def __init__(
        self,
        strike: float,
        maturity: str | pd.Timestamp,
        barriers: list[Barrier] | None = None,
    ) -> None:
        super().__init__(payment_date=maturity, barriers=barriers)
        self.strike = float(strike)

    def calc_amount(self, spot: np.ndarray) -> np.ndarray:
        return spot - self.strike


class Option(Contract):
    """
    This class is used to describe a call or put. Its characteristics (for now: barriers) decide
    how it behaves when it is run over a time series.
    """

    def __init__(
        self,
        kind: str,
        strike: float,
        maturity: str | pd.Timestamp,
        barriers: list[Barrier] | None = None,
    ) -> None:
        if kind not in ("call", "put"):
            raise ValueError(f"|Option Error| kind must be 'call' or 'put', got '{kind}'")

        super().__init__(payment_date=maturity, barriers=barriers)
        self.kind = kind
        self.strike = float(strike)

    def calc_amount(self, spot: np.ndarray) -> np.ndarray:
        if self.kind == "call":
            return np.maximum(spot - self.strike, 0.0)
        return np.maximum(self.strike - spot, 0.0)


class Product:
    """
    This class is used to hold a structured product as a plain list of legs (quantity, contract).
    The product has no rules of its own: everything happens inside the legs.
    """

    def __init__(self, name: str, legs: list[tuple[float, Contract]]) -> None:
        if not legs:
            raise ValueError("|Product Error| A product needs at least one leg")

        self.name = name
        self.legs = legs

    def calc_leg_payoffs(self, prices: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        This method of class Product runs every leg over the price paths.

        Parameters
        ----------
        prices : np.ndarray
            Price paths with shape (n_paths, n_dates).
        dates : pd.DatetimeIndex
            Dates of the series.

        Returns
        -------
        np.ndarray
            Payoff per path and leg with shape (n_paths, n_legs), quantities applied.
        """
        prices = np.atleast_2d(prices)
        leg_payoffs = np.column_stack(
            [
                quantity * contract.calc_payoff(prices=prices, dates=dates)
                for quantity, contract in self.legs
            ]
        )
        return leg_payoffs

    def calc_payoff(self, prices: np.ndarray, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        This method of class Product returns the total payoff over all legs, undiscounted.

        Parameters
        ----------
        prices : np.ndarray
            Price paths with shape (n_paths, n_dates).
        dates : pd.DatetimeIndex
            Dates of the series.

        Returns
        -------
        np.ndarray
            Total payoff per path.
        """
        return self.calc_leg_payoffs(prices=prices, dates=dates).sum(axis=1)

    def calc_barriers(self) -> list[Barrier]:
        """
        This method of class Product collects the distinct barriers of all legs.

        Parameters
        ----------
        None

        Returns
        -------
        list[Barrier]
            Barriers, each object listed once.
        """
        barriers = []
        for _, contract in self.legs:
            for barrier in contract.barriers:
                if not any(barrier is known for known in barriers):
                    barriers.append(barrier)
        return barriers

    def calc_last_payment_date(self) -> pd.Timestamp:
        """
        This method of class Product returns the last payment date over all legs.

        Parameters
        ----------
        None

        Returns
        -------
        pd.Timestamp
            Last payment date.
        """
        return max(contract.payment_date for _, contract in self.legs)

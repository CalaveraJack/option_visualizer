import pandas as pd

from option_visualizer.contracts import Barrier, Cash, Option, Product


class Desk:
    """
    This class is used as the structuring desk: it builds products only out of the traded atoms
    (Cash, Forward, Option) and their barriers. It never introduces a new contract type.
    """

    def __init__(self, tick: float = 0.01) -> None:
        self.tick = tick

    def build_vanilla(
        self,
        kind: str,
        strike: float,
        maturity: str | pd.Timestamp,
        quantity: float = 1.0,
    ) -> Product:
        """
        This method of class Desk builds a single vanilla call or put (Warrant, SSPA 2100).

        Parameters
        ----------
        kind : str
            'call' or 'put'.
        strike : float
            Strike level.
        maturity : str | pd.Timestamp
            Maturity date.
        quantity : float
            Number of options; negative for a short position.

        Returns
        -------
        Product
            Product with one option leg.
        """
        option = Option(kind=kind, strike=strike, maturity=maturity)
        return Product(name=f"{kind.capitalize()} {strike:g}", legs=[(quantity, option)])

    def build_digital(
        self,
        strike: float,
        maturity: str | pd.Timestamp,
        amount: float,
        barriers: list[Barrier] | None = None,
    ) -> Product:
        """
        This method of class Desk builds a digital as a tight call spread, one tick wide below the strike.

        Parameters
        ----------
        strike : float
            Level at or above which the full amount is paid.
        maturity : str | pd.Timestamp
            Maturity date.
        amount : float
            Amount paid when the spot is at or above the strike.
        barriers : list[Barrier] | None
            Barriers carried by both calls of the spread.

        Returns
        -------
        Product
            Long amount/tick calls at strike - tick, short amount/tick calls at strike.
        """
        quantity = amount / self.tick
        lower_call = Option(kind="call", strike=strike - self.tick, maturity=maturity, barriers=barriers)
        upper_call = Option(kind="call", strike=strike, maturity=maturity, barriers=barriers)

        return Product(
            name=f"Digital {strike:g} paying {amount:g}",
            legs=[(quantity, lower_call), (-quantity, upper_call)],
        )

    def build_barrier_reverse_convertible(
        self,
        notional: float,
        strike: float,
        barrier: float,
        coupon: float,
        maturity: str | pd.Timestamp,
    ) -> Product:
        """
        This method of class Desk builds a Barrier Reverse Convertible (SSPA 1230).

        Parameters
        ----------
        notional : float
            Nominal amount.
        strike : float
            Strike level of the embedded put (usually the initial fixing).
        barrier : float
            Down-and-in barrier level, monitored daily.
        coupon : float
            Guaranteed coupon as a fraction of the notional.
        maturity : str | pd.Timestamp
            Maturity date.

        Returns
        -------
        Product
            Cash (notional + coupon) and a short down-and-in put on notional / strike units.
        """
        knock_in = Barrier(level=barrier, direction="down", knock="in")
        put = Option(kind="put", strike=strike, maturity=maturity, barriers=[knock_in])

        return Product(
            name=f"Barrier Reverse Convertible {coupon:.1%}, barrier {barrier:g}",
            legs=[
                (1.0, Cash(amount=notional * (1.0 + coupon), payment_date=maturity)),
                (-notional / strike, put),
            ],
        )

    def build_autocallable(
        self,
        notional: float,
        strike: float,
        autocall_level: float,
        knock_in_level: float,
        coupon: float,
        observation_dates: list | pd.DatetimeIndex,
    ) -> Product:
        """
        This method of class Desk builds an autocallable Conditional Coupon Barrier Reverse Convertible
        (SSPA 1260). The autocall is no product rule: every leg carries an up-and-out barrier at the
        autocall level, observed on the observation dates before its own payment date.

        Parameters
        ----------
        notional : float
            Nominal amount.
        strike : float
            Strike level of the embedded put.
        autocall_level : float
            Level at or above which the product redeems early on an observation date.
        knock_in_level : float
            Down-and-in barrier of the put, monitored daily.
        coupon : float
            Coupon per observation period as a fraction of the notional, paid on redemption.
        observation_dates : list | pd.DatetimeIndex
            Observation dates; the last one is the final fixing.

        Returns
        -------
        Product
            Digitals (call spreads) per observation date, cash at maturity and a short put.
        """
        observation_dates = pd.DatetimeIndex(observation_dates)
        n_observations = len(observation_dates)
        legs = []

        for number, observation_date in enumerate(observation_dates, start=1):
            autocall_barrier = self.calc_autocall_barrier(
                autocall_level=autocall_level,
                earlier_dates=observation_dates[: number - 1],
            )

            if number < n_observations:
                amount = notional * (1.0 + number * coupon)
            else:
                amount = notional * number * coupon

            digital = self.build_digital(
                strike=autocall_level,
                maturity=observation_date,
                amount=amount,
                barriers=autocall_barrier,
            )
            legs += digital.legs

        final_date = observation_dates[-1]
        final_autocall_barrier = self.calc_autocall_barrier(
            autocall_level=autocall_level,
            earlier_dates=observation_dates[:-1],
        )
        knock_in = Barrier(level=knock_in_level, direction="down", knock="in")
        put = Option(
            kind="put",
            strike=strike,
            maturity=final_date,
            barriers=[knock_in] + final_autocall_barrier,
        )

        legs += [
            (1.0, Cash(amount=notional, payment_date=final_date, barriers=final_autocall_barrier)),
            (-notional / strike, put),
        ]

        return Product(
            name=f"Autocallable BRC {coupon:.1%} p.p., autocall {autocall_level:g}, barrier {knock_in_level:g}",
            legs=legs,
        )

    def calc_autocall_barrier(
        self,
        autocall_level: float,
        earlier_dates: pd.DatetimeIndex,
    ) -> list[Barrier]:
        """
        This method of class Desk creates the up-and-out barrier that switches a leg off once the
        product has been called on an earlier observation date.

        Parameters
        ----------
        autocall_level : float
            Autocall level.
        earlier_dates : pd.DatetimeIndex
            Observation dates before the leg's own payment date.

        Returns
        -------
        list[Barrier]
            One barrier, or no barrier for a leg on the first observation date.
        """
        if len(earlier_dates) == 0:
            return []
        return [Barrier(level=autocall_level, direction="up", knock="out", dates=earlier_dates)]

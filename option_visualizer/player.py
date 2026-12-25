import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.widgets import Button, Slider

from option_visualizer import theme
from option_visualizer.contracts import Cash, Forward, Option, Product


class Player:
    """
    This class is used to play a product over a time series. The series unfolds day by day; the payoff
    profile docked to the right of the chart shares its price axis and shows what the product pays if
    the price moved to that level now and stayed there until the end.
    """

    def __init__(
        self,
        product: Product,
        series: pd.Series,
        grid_size: int = 201,
        interval_ms: int = 80,
    ) -> None:
        if not isinstance(series.index, pd.DatetimeIndex):
            raise ValueError("|Player Error| The series needs a DatetimeIndex")
        if product.calc_last_payment_date() > series.index[-1]:
            raise ValueError(
                f"|Player Error| The series ends before the last payment date "
                f"{product.calc_last_payment_date().date()}"
            )

        self.product = product
        self.dates = series.index
        self.prices = series.to_numpy(dtype=float)
        self.interval_ms = interval_ms

        self.grid = self.calc_price_grid(grid_size=grid_size)
        self.profiles = self.calc_profiles()
        self.flat_payoffs = self.calc_flat_payoffs()
        self.cash_received = self.calc_cash_received()
        self.first_hits = self.calc_first_hits()
        self.events = self.calc_events()
        self.key_dates = self.calc_key_dates()

        self.position = 0
        self.playing = False
        self.figure = None

    def calc_price_grid(self, grid_size: int) -> np.ndarray:
        """
        This method of class Player chooses the price levels of the payoff profile.

        Parameters
        ----------
        grid_size : int
            Number of price levels.

        Returns
        -------
        np.ndarray
            Price levels covering the series, the strikes and the barriers, with some margin.
        """
        levels = [self.prices.min(), self.prices.max()]
        levels += [barrier.level for barrier in self.product.calc_barriers()]
        levels += self.calc_strikes()

        low, high = min(levels), max(levels)
        margin = 0.15 * (high - low)
        return np.linspace(max(low - margin, 0.0), high + margin, grid_size)

    def calc_strikes(self) -> list[float]:
        """
        This method of class Player collects the distinct option strikes of the product.

        Parameters
        ----------
        None

        Returns
        -------
        list[float]
            Strikes rounded to one decimal, so a tick-wide spread shows as one level.
        """
        strikes = {
            round(contract.strike, 1)
            for _, contract in self.product.legs
            if isinstance(contract, Option)
        }
        return sorted(strikes)

    def calc_what_if_paths(self, position: int, levels: np.ndarray) -> np.ndarray:
        """
        This method of class Player builds paths that follow the series up to a position and then
        stay flat at a given level until the end.

        Parameters
        ----------
        position : int
            Index of the current date.
        levels : np.ndarray
            Levels the price moves to after the current date.

        Returns
        -------
        np.ndarray
            Paths with shape (n_levels, n_dates).
        """
        paths = np.empty((len(levels), len(self.dates)))
        paths[:, : position + 1] = self.prices[: position + 1]
        paths[:, position + 1 :] = levels[:, None]
        return paths

    def calc_profiles(self) -> np.ndarray:
        """
        This method of class Player computes the payoff profile over the price grid for every date.

        Parameters
        ----------
        None

        Returns
        -------
        np.ndarray
            Total payoff with shape (n_dates, grid_size).
        """
        profiles = np.vstack(
            [
                self.product.calc_payoff(
                    prices=self.calc_what_if_paths(position=position, levels=self.grid),
                    dates=self.dates,
                )
                for position in range(len(self.dates))
            ]
        )
        return profiles

    def calc_flat_payoffs(self) -> np.ndarray:
        """
        This method of class Player computes, for every date, the payoff if the price stays where it is.

        Parameters
        ----------
        None

        Returns
        -------
        np.ndarray
            Total payoff per date.
        """
        columns = np.arange(len(self.dates))
        paths = np.where(columns[None, :] <= columns[:, None], self.prices[None, :], self.prices[:, None])
        return self.product.calc_payoff(prices=paths, dates=self.dates)

    def calc_cash_received(self) -> np.ndarray:
        """
        This method of class Player computes the cash paid out by the product up to every date.

        Parameters
        ----------
        None

        Returns
        -------
        np.ndarray
            Cumulative cash received per date on the realised series.
        """
        leg_payoffs = self.product.calc_leg_payoffs(prices=self.prices, dates=self.dates)[0]
        payment_dates = pd.DatetimeIndex([contract.payment_date for _, contract in self.product.legs])

        paid = payment_dates.values[None, :] <= self.dates.values[:, None]
        return (paid * leg_payoffs[None, :]).sum(axis=1)

    def calc_first_hits(self) -> dict[str, int]:
        """
        This method of class Player finds, per barrier label, the first date the realised series hits it.

        Parameters
        ----------
        None

        Returns
        -------
        dict[str, int]
            Date position of the first hit per barrier label; barriers never hit are left out.
        """
        first_hits = {}
        for _, contract in self.product.legs:
            for barrier in contract.barriers:
                hit_flags = barrier.calc_hit_flags(
                    prices=self.prices[None, :],
                    dates=self.dates,
                    until=contract.payment_date,
                )[0]
                if hit_flags.any():
                    label = barrier.calc_label()
                    first_hits[label] = min(first_hits.get(label, len(self.dates)), int(hit_flags.argmax()))
        return first_hits

    def calc_events(self) -> list[tuple[int, str]]:
        """
        This method of class Player lists what happens on the realised series: barrier hits and payments.

        Parameters
        ----------
        None

        Returns
        -------
        list[tuple[int, str]]
            Events as (date position, text), sorted by date.
        """
        events = [
            (position, f"{label} hit at {self.prices[position]:.2f}")
            for label, position in self.first_hits.items()
        ]

        leg_payoffs = self.product.calc_leg_payoffs(prices=self.prices, dates=self.dates)[0]
        payment_dates = pd.Series(
            leg_payoffs,
            index=[contract.payment_date for _, contract in self.product.legs],
        )
        for payment_date, amount in payment_dates.groupby(level=0).sum().items():
            if not np.isclose(amount, 0.0):
                events.append((self.dates.get_loc(payment_date), f"paid {amount:.2f}"))

        return sorted(events, key=lambda event: event[0])

    def calc_key_dates(self) -> dict[int, list[str]]:
        """
        This method of class Player collects the key dates of every leg: initial fixing, expiries and
        payments, and the observation dates of barriers monitored on given dates.

        Parameters
        ----------
        None

        Returns
        -------
        dict[int, list[str]]
            Per date position, the distinct roles of that date, sorted by date.
        """
        key_dates = {0: ["initial fixing"]}

        for _, contract in self.product.legs:
            if isinstance(contract, Option):
                role = f"{contract.kind} {round(contract.strike, 1):g}"
            elif isinstance(contract, Forward):
                role = f"forward {contract.strike:g}"
            elif isinstance(contract, Cash):
                role = f"cash {contract.amount:g}"
            else:
                role = type(contract).__name__.lower()
            key_dates.setdefault(self.dates.get_loc(contract.payment_date), []).append(role)

            for barrier in contract.barriers:
                if barrier.dates is None:
                    continue
                for observation_date in barrier.dates:
                    key_dates.setdefault(self.dates.get_loc(observation_date), []).append(
                        f"obs {barrier.calc_label()}"
                    )

        return {position: list(dict.fromkeys(roles)) for position, roles in sorted(key_dates.items())}

    def calc_barrier_groups(self) -> dict[str, dict]:
        """
        This method of class Player groups barriers that share level, direction and knock, for drawing.

        Parameters
        ----------
        None

        Returns
        -------
        dict[str, dict]
            Per barrier label: level, knock, monitored dates and whether monitoring is daily.
        """
        groups = {}
        for _, contract in self.product.legs:
            for barrier in contract.barriers:
                group = groups.setdefault(
                    barrier.calc_label(),
                    {"level": barrier.level, "knock": barrier.knock, "mask": np.zeros(len(self.dates), dtype=bool), "daily": False},
                )
                group["mask"] |= barrier.calc_monitoring_mask(dates=self.dates, until=contract.payment_date)
                group["daily"] |= barrier.dates is None
        return groups

    def build_figure(self) -> plt.Figure:
        """
        This method of class Player draws the static parts of the figure and creates the controls.

        Parameters
        ----------
        None

        Returns
        -------
        plt.Figure
            Figure with price chart, docked payoff profile, payoff history, event log and controls.
        """
        with plt.rc_context(theme.RC_PARAMS):
            figure = self.build_panels()

        self.figure = figure
        return figure

    def build_panels(self) -> plt.Figure:
        """
        This method of class Player creates panels and controls; called inside the theme's style context.

        Parameters
        ----------
        None

        Returns
        -------
        plt.Figure
            Styled figure.
        """
        figure = plt.figure(figsize=(14, 8))
        layout = figure.add_gridspec(
            2, 2, width_ratios=[4, 1.4], height_ratios=[3, 1.3],
            left=0.06, right=0.98, top=0.92, bottom=0.15, wspace=0.04, hspace=0.12,
        )
        self.ax_price = figure.add_subplot(layout[0, 0])
        self.ax_profile = figure.add_subplot(layout[0, 1], sharey=self.ax_price)
        self.ax_history = figure.add_subplot(layout[1, 0], sharex=self.ax_price)
        self.ax_events = figure.add_subplot(layout[1, 1])

        self.draw_price_panel()
        self.draw_profile_panel()
        self.draw_history_panel()
        self.ax_events.axis("off")
        self.events_text = self.ax_events.text(0.0, 1.0, "", va="top", family="monospace", fontsize=8, color=theme.TEXT)
        self.title = figure.suptitle("", color=theme.TEXT, fontsize=13, fontweight="bold")
        for ax in (self.ax_price, self.ax_profile, self.ax_history):
            theme.draw_corner_bracket(figure=figure, ax=ax)

        self.ax_button = figure.add_axes([0.06, 0.035, 0.07, 0.05])
        self.button = Button(self.ax_button, "PLAY", color=theme.PANEL_2, hovercolor=theme.BORDER)
        self.button.label.set_color(theme.GOLD)
        for spine in self.ax_button.spines.values():
            spine.set_edgecolor(theme.GOLD)
        self.button.on_clicked(lambda _: self.toggle_play())

        self.ax_slider = figure.add_axes([0.2, 0.045, 0.6, 0.03])
        self.slider = Slider(
            self.ax_slider, "DATE", 0, len(self.dates) - 1, valinit=0, valstep=1,
            color=theme.GOLD, track_color=theme.PANEL_2, initcolor="none", handle_style={"facecolor": theme.GOLD, "edgecolor": theme.BACKGROUND},
        )
        self.slider.label.set_color(theme.MUTED)
        self.slider.valtext.set_color(theme.GOLD)
        self.slider.on_changed(lambda value: self.render(position=int(value)))

        self.timer = figure.canvas.new_timer(interval=self.interval_ms)
        self.timer.add_callback(self.advance)
        figure.canvas.mpl_connect("key_press_event", self.on_key)
        return figure

    def draw_price_panel(self) -> None:
        """
        This method of class Player draws the price chart: strikes, barriers, key dates and the unfolding series.

        Parameters
        ----------
        None

        Returns
        -------
        None
            Artists are stored on the player.
        """
        ax = self.ax_price

        for strike in self.calc_strikes():
            ax.axhline(strike, color=theme.MUTED, linestyle=":", linewidth=1)

        self.key_date_lines = []
        for position, roles in self.key_dates.items():
            line = ax.axvline(self.dates[position], color=theme.BRASS, linestyle="--", linewidth=1, alpha=0.5)
            ax.text(
                self.dates[position], 0.98, ", ".join(roles) + "  ", transform=ax.get_xaxis_transform(),
                rotation=90, ha="left" if position == 0 else "right", va="top", fontsize=7, color=theme.MUTED,
            )
            self.key_date_lines.append((position, line))

        self.barrier_artists = {}
        for label, group in self.calc_barrier_groups().items():
            monitored_dates = self.dates[group["mask"]]
            if group["daily"]:
                artist, = ax.plot(monitored_dates, np.full(len(monitored_dates), group["level"]), linewidth=1.5, color=theme.BRASS, label=label)
            else:
                artist, = ax.plot(monitored_dates, np.full(len(monitored_dates), group["level"]), linestyle="none", marker="D", markersize=5, color=theme.BRASS, label=label)
            self.barrier_artists[label] = (artist, group["knock"])

        self.price_line, = ax.plot([], [], color=theme.GOLD, linewidth=1.3)
        self.price_dot, = ax.plot([], [], "o", color=theme.GOLD, markeredgecolor=theme.TEXT)
        self.price_level = ax.axhline(self.prices[0], color=theme.TEXT, linewidth=0.6, alpha=0.3)

        ax.set_xlim(self.dates[0], self.dates[-1])
        ax.set_ylim(self.grid[0], self.grid[-1])
        ax.set_ylabel("UNDERLYING")
        ax.tick_params(labelbottom=False)
        if self.barrier_artists:
            ax.legend(loc="lower left", fontsize=8)

    def draw_profile_panel(self) -> None:
        """
        This method of class Player draws the payoff profile docked to the price chart.

        Parameters
        ----------
        None

        Returns
        -------
        None
            Artists are stored on the player.
        """
        ax = self.ax_profile

        ax.plot(self.profiles[0], self.grid, color=theme.MUTED, linestyle="--", linewidth=1, label="at start")
        self.profile_line, = ax.plot([], [], color=theme.GOLD, linewidth=2, label="if price moves here\nand stays")
        self.profile_dot, = ax.plot([], [], "o", color=theme.GOLD, markeredgecolor=theme.TEXT)
        self.profile_level = ax.axhline(self.prices[0], color=theme.TEXT, linewidth=0.6, alpha=0.3)
        ax.axvline(0.0, color=theme.BORDER, linewidth=0.8)

        low, high = self.profiles.min(), self.profiles.max()
        margin = 0.08 * max(high - low, 1.0)
        ax.set_xlim(low - margin, high + margin)
        ax.set_xlabel("PAYOFF")
        ax.tick_params(labelleft=False)
        ax.legend(loc="upper left", fontsize=8)

    def draw_history_panel(self) -> None:
        """
        This method of class Player draws the payoff history below the price chart.

        Parameters
        ----------
        None

        Returns
        -------
        None
            Artists are stored on the player.
        """
        ax = self.ax_history

        self.flat_line, = ax.plot([], [], color=theme.GOLD, label="payoff if price stays flat from here")
        self.cash_line, = ax.step([], [], where="post", color=theme.GREEN, label="cash received")

        values = np.concatenate([self.flat_payoffs, self.cash_received])
        margin = 0.08 * max(values.max() - values.min(), 1.0)
        ax.set_ylim(values.min() - margin, values.max() + margin)
        ax.set_ylabel("PAYOFF")
        ax.legend(loc="upper left", fontsize=8)

    def render(self, position: int) -> None:
        """
        This method of class Player redraws everything that changes with the date.

        Parameters
        ----------
        position : int
            Index of the date to show.

        Returns
        -------
        None
            The figure is updated.
        """
        self.position = position
        shown_dates = self.dates[: position + 1]
        price = self.prices[position]

        self.price_line.set_data(shown_dates, self.prices[: position + 1])
        self.price_dot.set_data([self.dates[position]], [price])
        self.price_level.set_ydata([price, price])

        upcoming = [key_position for key_position, _ in self.key_date_lines if key_position > position]
        for key_position, line in self.key_date_lines:
            is_next = bool(upcoming) and key_position == upcoming[0]
            line.set_color(theme.GOLD if is_next else theme.BRASS)
            line.set_alpha(0.9 if is_next else 0.5)

        self.profile_line.set_data(self.profiles[position], self.grid)
        self.profile_dot.set_data([self.flat_payoffs[position]], [price])
        self.profile_level.set_ydata([price, price])

        self.flat_line.set_data(shown_dates, self.flat_payoffs[: position + 1])
        self.cash_line.set_data(shown_dates, self.cash_received[: position + 1])

        for label, (artist, knock) in self.barrier_artists.items():
            is_hit = self.first_hits.get(label, len(self.dates)) <= position
            artist.set_color(theme.KNOCKED[knock] if is_hit else theme.BRASS)

        past_events = [f"{self.dates[event_position].date()}  {text}" for event_position, text in self.events if event_position <= position]
        self.events_text.set_text("EVENTS\n\n" + ("\n".join(past_events[-12:]) or "none yet"))

        self.slider.valtext.set_text(str(self.dates[position].date()))
        self.title.set_text(f"{self.product.name.upper()}    |    {self.dates[position].date()}    S = {price:.2f}")
        self.figure.canvas.draw_idle()

    def advance(self) -> None:
        """
        This method of class Player moves one date forward while playing, and stops at the end.

        Parameters
        ----------
        None

        Returns
        -------
        None
            The slider moves, which triggers render().
        """
        if self.position >= len(self.dates) - 1:
            self.toggle_play()
            return
        self.slider.set_val(self.position + 1)

    def toggle_play(self) -> None:
        """
        This method of class Player switches between play and pause.

        Parameters
        ----------
        None

        Returns
        -------
        None
            The timer is started or stopped.
        """
        self.playing = not self.playing
        if self.playing:
            if self.position >= len(self.dates) - 1:
                self.slider.set_val(0)
            self.timer.start()
        else:
            self.timer.stop()
        self.button.label.set_text("PAUSE" if self.playing else "PLAY")

    def on_key(self, event) -> None:
        """
        This method of class Player handles the keyboard: space plays or pauses, arrows step, home/end jump.

        Parameters
        ----------
        event : matplotlib.backend_bases.KeyEvent
            Key press event.

        Returns
        -------
        None
            The slider moves or play is toggled.
        """
        steps = {"right": self.position + 1, "left": self.position - 1, "home": 0, "end": len(self.dates) - 1}
        if event.key == " ":
            self.toggle_play()
        elif event.key in steps:
            self.slider.set_val(min(max(steps[event.key], 0), len(self.dates) - 1))

    def show(self) -> None:
        """
        This method of class Player opens the interactive window.

        Parameters
        ----------
        None

        Returns
        -------
        None
            Blocks until the window is closed.
        """
        self.build_figure()
        self.render(position=0)
        plt.show()

    def save_frame(self, position: int, file_name: str) -> None:
        """
        This method of class Player saves the picture of one date to an image file.

        Parameters
        ----------
        position : int
            Index of the date to show.
        file_name : str
            Output image path.

        Returns
        -------
        None
            The image is written to disk.
        """
        if self.figure is None:
            self.build_figure()
        self.slider.set_val(position)
        self.render(position=position)
        self.figure.savefig(file_name, dpi=90)

![Modular Contracts](docs/banner.png)

# Option Visualizer

A small structuring desk for derivatives. Every product is built from three traded atoms (`Cash`, `Forward`, `Option`) whose characteristics (barriers for now) decide how they behave when run over a time series. A player shows a product unfolding along the series, with its payoff profile docked to the price chart.

Goal and plan: replicate the full SSPA Swiss Derivative Map, then OTC exotics and CLNs. See [docs/ROADMAP.md](docs/ROADMAP.md).

![Autocallable mid-life](docs/screenshots/autocall_running.png)

## Run

```bash
uv run main.py                # autocallable on a simulated path
uv run main.py brc 5          # Barrier Reverse Convertible, seed 5 (knocks in)
uv run main.py call
uv run main.py digital
uv run pytest
```

Controls: Play/Pause button or space, slider, left/right arrows, home/end.

## Reading the player

- **Price chart:** the series unfolds. Dotted lines are strikes; brass lines and diamonds are barriers (green once knocked in, red once knocked out). Dashed verticals are the key dates of the legs (initial fixing, observations, expiries, payments), each labelled with what happens on it; the next one is gold.
- **Payoff profile (right, shares the price axis):** what the product pays if the price moved to that level now and stayed there until the end. The dot is today's price. The dashed line is the profile at the start, so you see how events reshape it.
- **History (bottom):** the dot's payoff over time and the cash already received.
- **Events (bottom right):** barrier hits and payments so far.

The look follows [Strategy Forge](https://github.com/CalaveraJack/strategy_forge): warm black, gold, brass lines, corner brackets.

| Autocallable, called on the 2nd observation | Barrier Reverse Convertible after knock-in |
|---|---|
| ![Autocallable called](docs/screenshots/autocall_called.png) | ![BRC knocked in](docs/screenshots/brc_knocked_in.png) |

## Layout

```text
option_visualizer/
  contracts.py   Barrier, Contract, Cash, Forward, Option, Product
  desk.py        Desk: builds products from atoms (vanilla, digital, BRC, autocallable)
  market.py      MarketData: simulated (GBM) or CSV series
  player.py      Player: interactive view over a series
  theme.py       colours, fonts and corner brackets (Strategy Forge identity)
main.py          demo entry point
tests/           parity and product path tests
```

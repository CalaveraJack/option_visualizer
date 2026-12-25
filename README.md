# Option Visualizer

A small structuring desk for derivatives. Every product is built from three traded atoms (`Cash`, `Forward`, `Option`) whose characteristics (barriers for now) decide how they behave when run over a time series. A player shows a product unfolding along the series, with its payoff profile docked to the price chart.

Goal and plan: replicate the full SSPA Swiss Derivative Map, then OTC exotics and CLNs. See [docs/ROADMAP.md](docs/ROADMAP.md).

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

- **Price chart:** the series unfolds; dotted lines are strikes, orange lines/diamonds are barriers (green once knocked in, red once knocked out), dashed verticals are payment dates.
- **Payoff profile (right, shares the price axis):** what the product pays if the price moved to that level now and stayed there until the end. The dot is today's price. Grey dashed is the profile at the start, so you see how events reshape it.
- **History (bottom):** the dot's payoff over time and the cash already received.

## Layout

```text
option_visualizer/
  contracts.py   Barrier, Contract, Cash, Forward, Option, Product
  desk.py        Desk: builds products from atoms (vanilla, digital, BRC, autocallable)
  market.py      MarketData: simulated (GBM) or CSV series
  player.py      Player: interactive view over a series
main.py          demo entry point
tests/           parity and product path tests
```

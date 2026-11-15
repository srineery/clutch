# Clutch
**Volatility surfaces in NBA betting markets.**

Models the NBA score margin as a diffusion, $dX_t = \mu\,dt + \sigma\,dW_t$, prices win probability as a digital claim, and asks:

1. Is there a volatility smile in NBA betting markets?
2. Does a local-volatility model $\sigma(t, x)$ hedge playoff futures better than constant volatility?

## Layout
```
src/clutch/
  data/        play-by-play, odds, series prices
  models/      Brownian, implied vol, local vol, regimes, team strength
  numerics/    finite differences, Monte Carlo
  pricing/     playoff series / championship claims
  hedging/     Kelly sizing, hedging backtest
  evaluation/  calibration metrics
notebooks/     exploration
scripts/       pipelines
tests/
reports/       figures and write-up
docs/          timeline, study notes
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## References
- Stern (1994), *A Brownian Motion Model for the Progress of Sports Scores*, JASA.
- Polson & Stern (2015), *The Implied Volatility of a Sports Game*, JQAS.

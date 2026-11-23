# Clutch
**Volatility smiles in NBA betting markets.**

Models the NBA score margin as a diffusion,

$$dX_t = \mu\,dt + \sigma\,dW_t,\qquad t \in [0, 1],$$

so that home win probability is a digital claim,

$$P(t, x) = \Phi\!\left(\frac{x + \mu(1-t)}{\sigma\sqrt{1-t}}\right),$$

and asks: **is there a volatility smile in NBA betting markets?** That is, does the market-implied volatility
$\sigma_{IV} = \mu / \Phi^{-1}(p)$ vary systematically with the pre-game spread?

## What it does
1. Ingests NBA play-by-play and builds score-margin paths $X_t$.
2. Loads closing spreads and moneylines and removes the bookmaker margin.
3. Fits the constant-volatility model; computes win probabilities and Greeks.
4. Compares implied and realised volatility game by game and tests for a smile.
5. Evaluates calibration (Brier score, log-loss, reliability diagrams).
6. Prices best-of-seven playoff series by Monte Carlo and compares with market prices.

## Layout
```
src/clutch/
  data/        play-by-play, closing odds, series prices
  models/      Brownian model, implied vs realised volatility
  pricing/     playoff series Monte Carlo
  evaluation/  calibration metrics
notebooks/     exploration
scripts/       pipeline entry points
tests/
reports/       figures and results
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## References
- Stern (1994), *A Brownian Motion Model for the Progress of Sports Scores*, JASA.
- Polson & Stern (2015), *The Implied Volatility of a Sports Game*, JQAS.

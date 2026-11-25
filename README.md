# clutch
 the idea for this came to me when i saw the knicks come back from like 55 points down against the spurs in the 2026 nba finals  
the knicks had a 0.001% chance of winning or something absurd like that 


## what it does
models the score margin as brownian motion and backs out the volatility the betting market is implying for each game  
then tests for a volatility smile: does implied vol depend on how big the spread is  
also prices best-of-seven playoff series by monte carlo and compares with market prices

## data
- play-by-play: nba stats api via `nba_api`, 2023-24 and 2024-25 regular seasons
- odds: spreads and moneylines from `Data/OddsData.sqlite` in [kyleskom/NBA-Machine-Learning-Sports-Betting](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting)
## setup (if you even care)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## run
```bash
python scripts/fetch_pbp.py 2024-25 2023-24
pytest -q
```

## references
- Stern (1994), *A Brownian Motion Model for the Progress of Sports Scores*, JASA.
- Polson & Stern (2015), *The Implied Volatility of a Sports Game*, JQAS.

# massive shoutout to hal stern 
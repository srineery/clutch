# clutch
 the idea for this came to me when i saw the knicks come back from like 55 points down against the spurs in the 2026 nba finals  
the knicks had a 0.001% chance of winning or something absurd like that  
i wanted to figure out how i could calculate it myself


## what it does
prices best-of-seven playoff series by monte carlo and compares with market prices

## setup (if you even care)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## references
- Stern (1994), *A Brownian Motion Model for the Progress of Sports Scores*, JASA.
- Polson & Stern (2015), *The Implied Volatility of a Sports Game*, JQAS.

# massive shoutout to hal stern 
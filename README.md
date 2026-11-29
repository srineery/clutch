# clutch
this idea came to me when i saw the knicks come back from like 55 down against the spurs in the 2026 finals  
they had a 0.001% chance or something stupid like that so i wanted to see how betting markets price this stuff

## what it does
treats the score margin as brownian motion and backs out the volatility the market is implying each game  
then checks if that vol changes with the spread, how well the odds actually predict winners, and prices playoff series

## data
- play-by-play from `nba_api`, 2023-24 and 2024-25
- odds from [kyleskom/NBA-Machine-Learning-Sports-Betting](https://github.com/kyleskom/NBA-Machine-Learning-Sports-Betting) (drop `Data/OddsData.sqlite` into `data/raw/odds/`)

## what came out
![smile](reports/figures/smile.png)

implied vol drifts down about a point as the spread grows (probit curve t 6.8), real outcomes don't move (σ ≈ 13 everywhere)  
so the market's a bit too confident in big favourites  
the big jump in the first bin is mostly noise from dividing by small spreads

interestingly, fitting σ off quarter by quarter moves gives 17 but final margins only give 13.5  
leads shrink during games so brownian motion overstates how much the score really wanders

![reliability](reports/figures/reliability.png)

markets well calibrated, the model gets close once σ is 13.5 instead of 17  
series pricer got 6 of 8 first round series in 2024-25

thats about what the model expected (5.8), will test it on more seasons if i feel like it
## run
```bash
pip install -r requirements.txt && pip install -e .
python scripts/fetch_pbp.py 2024-25 2023-24
python scripts/build_data.py 2023-24 2024-25
```

## references
- Stern (1994), *A Brownian Motion Model for the Progress of Sports Scores*
- Polson & Stern (2015), *The Implied Volatility of a Sports Game*

shoutout hal stern

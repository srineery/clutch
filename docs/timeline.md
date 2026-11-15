# Clutch — Timeline (summer 2026–27, ~25 h/week)

| Wk | Dates | Learn | Build | Code |
|---|---|---|---|---|
| 1 | 16–22 Nov | Linear algebra refresh (eigen, norms, conditioning) | Pull + cache play-by-play | `data/pbp.py` |
| 2 | 23–29 Nov | Shreve I ch. 1–2; analysis refresh | Merge closing lines + series prices | `data/odds.py`, `data/series.py` |
| 3 | 30 Nov–6 Dec | Shreve II ch. 3 (BM, quadratic variation) | Fit mu, sigma; win probability | `models/brownian.py` |
| 4 | 7–13 Dec | Shreve II ch. 4.1–4.4 (Itô) | Implied vs realised sigma | `models/implied_vol.py` |
| 5 | 14–20 Dec | Shreve II §4.5, §5.2 (BSM PDE, Girsanov) | Win-prob Greeks | `models/brownian.py` |
| 6 | 21–27 Dec | Shreve II ch. 6 (Feynman–Kac) | **M1: smile test + write-up** | `evaluation/calibration.py` |
| 7 | 28 Dec–3 Jan | LeVeque ch. 9 (FD, stability) | FD solver, convergence plot | `numerics/fd.py` |
| 8 | 4–10 Jan | Gatheral ch. 1–3 (Dupire) | **M2: local vol sigma(t, x)** | `models/local_vol.py` |
| 9 | 11–17 Jan | Glasserman ch. 3–4 | **M3: playoff MC pricer** | `numerics/mc.py`, `pricing/playoffs.py` |
| 10 | 18–24 Jan | Norris ch. 1–3 (Markov chains) | Lineups from substitutions | `data/pbp.py` |
| 11 | 25–31 Jan | Rabiner HMM; EM | Regime-switching sigma | `models/regimes.py` |
| 12 | 1–7 Feb | Särkkä (Kalman, particle filters) | Latent team strength | `models/strength.py` |
| 13 | 8–14 Feb | Kelly (Thorp); discrete hedging | **M4: hedging backtest** | `hedging/` |
| 14 | 15–21 Feb | Buffer | README, figures, 3–4 page report | `reports/` |

Cut line if behind: drop weeks 10–12 first.

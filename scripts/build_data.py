"""rebuild margins odds and the per game volatility table from raw data then run the smile test and calibration"""
import sys

import numpy as np
import pandas as pd

from clutch.data.odds import PROCESSED_DIR, build_odds
from clutch.data.pbp import build_margins
from clutch.evaluation.calibration import brier_score, log_loss, plot_reliability
from clutch.models.brownian import fit_sigma, win_prob
from clutch.models.implied_vol import end_sigma, implied_sigma, plot_smile, probit_test, realised_sigma, smile_test

FIGURES = PROCESSED_DIR.parents[1] / "reports" / "figures"


def main(seasons: list[str]) -> int:
    if not seasons:
        print(__doc__)
        return 1

    margins = pd.concat([build_margins(s) for s in seasons], ignore_index=True)
    odds = pd.concat([build_odds(s) for s in seasons], ignore_index=True)

    mu_hat, sigma_hat = fit_sigma(margins)
    print(f"fitted on {margins['game_id'].nunique()} games: mu {mu_hat:.2f} sigma {sigma_hat:.2f}")

    # drop the games where the odds file got the result wrong
    vol = odds[odds["odds_margin_ok"]].drop(columns="odds_margin_ok")

    # realised vol from quarter steps and from the final margin then implied vol under both vig methods
    mu = vol.set_index("game_id")["mu"]
    vol = vol.join(realised_sigma(margins, mu), on="game_id").join(end_sigma(margins, mu), on="game_id")
    for method in ["normalise", "midpoint"]:
        vol[f"sigma_iv_{method}"] = implied_sigma(vol["mu"], vol[f"p_{method}"])
        # the final margin is what the market prices so thats the gap that counts
        vol[f"gap_{method}"] = vol[f"sigma_iv_{method}"] - vol["sigma_end"]

    vol.to_parquet(PROCESSED_DIR / "vol.parquet", index=False)
    print(f"saved {len(vol)} games to vol.parquet")

    # the smile test on implied vol realised vol and the gap between them
    kept = vol[vol["sigma_iv_normalise"].notna()]
    columns = ["sigma_iv_normalise", "sigma_iv_midpoint", "sigma_end", "sigma_rv", "gap_normalise", "gap_midpoint"]
    print(pd.DataFrame([smile_test(kept, c) for c in columns]).round(4).to_string())

    # same question in probit space using every game so small spreads cant blow up the ratio
    print(pd.DataFrame([probit_test(vol, p) for p in ["p_normalise", "p_midpoint"]]).round(4).to_string())

    labels = {"sigma_iv_normalise": "implied (normalise)", "sigma_iv_midpoint": "implied (midpoint)", "sigma_end": "realised (final margin)"}
    plot_smile(kept, labels, FIGURES / "smile.png")

    # did home win including overtime
    games = pd.concat([pd.read_parquet(PROCESSED_DIR / f"games_{s}.parquet") for s in seasons])
    won = vol["game_id"].map(games.set_index("game_id")["final_margin"] > 0)

    # spread of end of regulation margins around the spread as a second sigma for the model
    sigma_end = (vol["sigma_end"] ** 2 * 2 / np.pi).mean() ** 0.5

    probs = {
        "market (normalise)": vol["p_normalise"],
        f"model sigma {sigma_hat:.2f}": win_prob(0, 0, vol["mu"], sigma_hat),
        f"model sigma {sigma_end:.2f}": win_prob(0, 0, vol["mu"], sigma_end),
    }
    scores = pd.DataFrame({label: {"brier": brier_score(p, won), "log_loss": log_loss(p, won)} for label, p in probs.items()})
    print(scores.T.round(4).to_string())

    plot_reliability(probs, won, FIGURES / "reliability.png")
    print(f"saved figures to {FIGURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

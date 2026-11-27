"""rebuild margins odds and the per game volatility table from raw data then run the smile test"""
import sys

import pandas as pd

from clutch.data.odds import PROCESSED_DIR, build_odds
from clutch.data.pbp import build_margins
from clutch.models.brownian import fit_sigma
from clutch.models.implied_vol import implied_sigma, plot_smile, realised_sigma, smile_test

FIGURE = PROCESSED_DIR.parents[1] / "reports" / "figures" / "smile.png"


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

    # realised vol for every game then implied vol and the gap under both vig methods
    vol = vol.join(realised_sigma(margins, vol.set_index("game_id")["mu"]), on="game_id")
    for method in ["normalise", "midpoint"]:
        vol[f"sigma_iv_{method}"] = implied_sigma(vol["mu"], vol[f"p_{method}"])
        vol[f"gap_{method}"] = vol[f"sigma_iv_{method}"] - vol["sigma_rv"]

    vol.to_parquet(PROCESSED_DIR / "vol.parquet", index=False)
    print(f"saved {len(vol)} games to vol.parquet")

    # the smile test on implied vol realised vol and the gap between them
    kept = vol[vol["sigma_iv_normalise"].notna()]
    columns = ["sigma_iv_normalise", "sigma_iv_midpoint", "sigma_rv", "gap_normalise", "gap_midpoint"]
    print(pd.DataFrame([smile_test(kept, c) for c in columns]).round(4).to_string())

    labels = {"sigma_iv_normalise": "implied (normalise)", "sigma_iv_midpoint": "implied (midpoint)", "sigma_rv": "realised"}
    plot_smile(kept, labels, FIGURE)
    print(f"saved {FIGURE}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

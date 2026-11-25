"""download play by play for the seasons given on the command line"""
import sys

from clutch.data.pbp import fetch_season


def main(seasons: list[str]) -> int:
    if not seasons:
        print(__doc__)
        return 1

    n_failed = 0
    for season in seasons:
        n_failed += len(fetch_season(season))

    if n_failed:
        print(f"{n_failed} games failed, run the same command again to retry them")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

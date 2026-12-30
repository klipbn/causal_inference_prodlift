"""Estimate the public mpdta contrast with county-clustered errors."""

import prodlift as lift


def main() -> None:
    data = lift.data.load("mpdta")
    cohort = data["first.treat"]
    data["treated"] = ((cohort > 0) & (data.year >= cohort)).astype(int)
    effect = lift.bridge.pyfixest.feols(
        "lemp ~ treated | countyreal + year", data, vcov={"CRV1": "countyreal"}
    )
    print(effect.summary(), effect.absolute, effect.se)


if __name__ == "__main__":
    main()

"""Claim-aware decisions and approximate sample requirements."""

from dataclasses import dataclass
from math import ceil, isfinite

from scipy.special import ndtri

from ..core.effect import Claim, Effect
from ..core.i18n import tr
from ..core.registry import method
from .money import Decision, Money, _se


@dataclass(frozen=True)
class Verdict:
    """Decision code and estimated total sample size."""

    code: str
    required_n: int | None = None
    basis: str = "units"

    def summary(self, lang: str | None = None) -> str:
        """Render the decision in the selected language."""
        if self.required_n is not None:
            return tr("decision." + self.basis, lang, n=self.required_n)
        return tr("decision." + self.code, lang)


@method(
    id="decide.verdict",
    needs=Effect,
    kind="diagnostic",
    tier="validated",
    assumptions=("decision.verdict_assumption",),
    references=("https://www.itl.nist.gov/div898/handbook/eda/section3/eda3661.htm",),
    coverage=("test_decide.py::test_boundary_actions",),
)
def verdict(effect: Effect, money: Money, decision: Decision) -> Verdict:
    """Apply claim and risk gates before recommending rollout.

    For fixed inputs, approximate total n for 90% confidence on the
    observed side of break-even assuming SE proportional to 1/sqrt(n).

    Examples
    --------
    >>> from prodlift import Effect, Interval, decide
    >>> e=Effect("did","y","ATT",Interval(2,2,2))
    >>> d=Decision(3,4)
    >>> verdict(e,decide.money(e,d),d).code
    'no_claim'
    """
    if effect.claim not in (Claim.CAUSAL, Claim.CAUSAL_IF):
        return Verdict("no_claim")
    p, w = money.prob_positive, money.prob_worth
    se = _se(effect)
    if not all(map(isfinite, (se, p, w, money.p10, effect.absolute.value))):
        return Verdict("more_data")
    if p >= 0.9 and w >= 0.5 and (decision.max_loss is None or money.p10 >= -decision.max_loss):
        return Verdict("ship")
    if p <= 0.1:
        return Verdict("stop")
    gap = abs(effect.absolute.value - money.breakeven_effect)
    if (
        gap
        and se
        and 0.1 < p < 0.9
        and all(
            isinstance(x, (int, float))
            for x in (decision.unit_value, decision.scale, decision.cost)
        )
    ):
        for key in ("units", "post", "periods", "clusters", "rows"):
            n = effect.n.get(key, 0)
            if n > 0:
                ratio = float(ndtri(0.9)) * se / gap
                total = n * ratio * ratio
                if isfinite(total) and total > n:
                    return Verdict("more_data", ceil(total), key)
    return Verdict("more_data")

"""Sponsored-search ad auction: rank by eCPM, charge generalized second price (GSP)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AdCandidate:
    ad_id: str
    bid: float          # advertiser's maximum cost per click
    pctr: float         # predicted click probability for this query, calibrated
    relevance: float = 1.0  # relevance score to the query, used as a quality gate

    @property
    def ecpm(self) -> float:
        """Expected revenue per 1000 impressions if charged the full bid."""
        return 1000.0 * self.bid * self.pctr


@dataclass(frozen=True)
class AuctionWinner:
    ad_id: str
    slot: int        # 0 = top ad slot
    ecpm: float
    price: float     # cost per click actually charged
    pctr: float


def run_auction(candidates, n_slots: int, reserve_ecpm: float = 0.0, min_relevance: float = 0.0):
    """Run one auction.

    1. Drop ads below the relevance gate or the reserve price.
    2. Rank the rest by eCPM = 1000 * bid * pCTR.
    3. Each winner pays the smallest per-click price that keeps its position:
       price_i = max(next eCPM, reserve eCPM) / (1000 * pCTR_i), never above its own bid.
    """
    eligible = [
        c for c in candidates
        if c.pctr > 0 and c.relevance >= min_relevance and c.ecpm >= reserve_ecpm
    ]
    ranked = sorted(eligible, key=lambda c: (-c.ecpm, c.ad_id))
    winners = []
    for slot, c in enumerate(ranked[:n_slots]):
        next_ecpm = ranked[slot + 1].ecpm if slot + 1 < len(ranked) else 0.0
        price = max(next_ecpm, reserve_ecpm) / (1000.0 * c.pctr)
        winners.append(AuctionWinner(c.ad_id, slot, c.ecpm, min(price, c.bid), c.pctr))
    return winners


def expected_revenue(winners, slot_examination=None) -> float:
    """Expected revenue of one auction = sum of price * P(click) over winners.

    slot_examination[i] scales pCTR for slot i (1.0 for the top slot) if given.
    """
    total = 0.0
    for w in winners:
        exam = 1.0 if slot_examination is None else slot_examination[w.slot]
        total += w.price * w.pctr * exam
    return total

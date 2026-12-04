"""IOC order lifetime, price formation, and sequenced displayed liquidity."""

from dataclasses import dataclass
from decimal import Decimal

from .config import BPS, ZERO, integer, number, rounded


def positive(x):
    x = number(x)
    if x <= 0:
        raise ValueError("price or quantity must be positive")
    return x


@dataclass
class Order:
    id: int
    asset: str
    side: int
    quantity: Decimal
    remaining: Decimal
    decision: int
    submission: int
    arrival: int
    expires: int
    limit: Decimal | None
    arrival_depth: dict[Decimal, Decimal] | None = None
    arrival_update_id: int | None = None


class Orders:
    def __init__(self, config, journal):
        self.cfg = config
        self.journal = journal
        self.pending = {}
        self.counter = 0

    def status(self, o, t, status, reason=None, seq=None):
        self.journal(
            "orders",
            dict(
                id=o.id,
                asset=o.asset,
                ts=t,
                seq=seq,
                status=status,
                reason=reason,
                side=o.side,
                quantity=o.quantity,
                remaining=o.remaining,
                decision_ms=o.decision,
                submission_ms=o.submission,
                arrival_ms=o.arrival,
                arrival_update_id=o.arrival_update_id,
                expiry_ms=o.expires,
                limit=o.limit,
            ),
        )

    def submit(self, e, delta, limit, c):
        a = e["asset"]
        t = e["ts"]
        self.counter += 1
        sub = t + self.cfg.decision_latency_ms
        arrival = sub + self.cfg.network_latency_ms
        o = Order(
            self.counter,
            a,
            1 if delta > 0 else -1,
            abs(delta),
            abs(delta),
            t,
            sub,
            arrival,
            arrival + self.cfg.order_ttl_ms,
            limit,
        )
        self.status(o, t, "scheduled", seq=e["seq"])
        if (
            o.quantity != rounded(o.quantity, c.lot)
            or o.quantity < c.min_qty
            or o.quantity * number(e["price"]) * c.multiplier < c.min_notional
        ):
            self.status(o, t, "rejected", "lot_or_minimum", e["seq"])
            return
        self.pending[a] = o

    def finish(self, o, t, status, reason=None, seq=None):
        self.status(o, t, status, reason, seq)
        del self.pending[o.asset]


@dataclass(frozen=True)
class Take:
    qty: Decimal
    price: Decimal
    reference: Decimal
    spread: Decimal  # adverse quote/base components; multiply by filled base units
    slippage: Decimal
    impact: Decimal
    basis: str


class Book:
    def __init__(self):
        self.sides = ({}, {})
        self.available = ({}, {})
        self.last_seq = None
        self.highest_sequence = -1
        self.time = None
        self.valid = False
        self.problem = "missing_book"

    def invalidate(self, reason):
        self.valid = False
        self.problem = reason

    def update(self, e, c, max_age):
        seq = integer(e["update_id"])
        snap = e["kind"] == "snapshot"
        if (
            seq < self.highest_sequence
            or seq == self.highest_sequence
            and (self.valid or not snap)
        ):
            self.invalidate("old_book_sequence")
            return
        self.highest_sequence = seq
        if not snap:
            prev = integer(e["previous_id"])
            if seq <= prev:
                raise ValueError("non-advancing depth update")
            if not self.valid or prev != self.last_seq or e["ts"] - self.time > max_age:
                self.invalidate("book_sequence_gap_or_stale")
                return
        for idx, name in enumerate(("bids", "asks")):
            old = self.sides[idx]
            available = self.available[idx]
            seen = set()
            for p, q in e[name]:
                p = positive(p)
                q = number(q)
                if q < 0 or p % c.tick or q % c.lot or p in seen:
                    raise ValueError("invalid or repeated L2 level")
                seen.add(p)
                # Only additional displayed size creates additional executable size.
                # Reductions remove remaining liquidity first.
                avail = max(ZERO, available.get(p, ZERO) + q - old.get(p, ZERO))
                if q:
                    old[p] = q
                    available[p] = avail
                else:
                    old.pop(p, None)
                    available.pop(p, None)
            if snap:
                for p in old.keys() - seen:
                    del old[p]
                    del available[p]
        self.time = e["ts"]
        self.last_seq = seq
        if not all(self.sides) or max(self.sides[0]) >= min(self.sides[1]):
            self.invalidate("empty_or_crossed_book")
            return
        self.valid = True
        self.problem = None

    def at_arrival(self, o):
        # Bound confirmed execution to liquidity the IOC could already reach
        # at arrival. A price improvement after arrival cannot turn a passive
        # limit into a fill.
        remaining = o.quantity
        levels = {}
        for offer in self.offers(o):
            qty = min(remaining, offer.qty)
            levels[offer.price] = qty
            remaining -= qty
            if not remaining:
                break
        o.arrival_depth = levels
        o.arrival_update_id = self.last_seq
        return bool(levels)

    def offers(self, o):
        buy = o.side == 1
        side = int(buy)
        bid, ask = max(self.sides[0]), min(self.sides[1])
        mid = (bid + ask) / 2
        touch = ask if buy else bid
        for p in sorted(self.available[side], reverse=not buy):
            if o.limit is not None and o.side * (p - o.limit) > 0:
                break
            qty = min(o.remaining, self.available[side][p])
            if o.arrival_depth is not None:
                qty = min(qty, o.arrival_depth.get(p, ZERO))
            if qty:
                yield Take(
                    qty,
                    p,
                    mid,
                    (ask - bid) / 2,
                    o.side * (p - touch),
                    ZERO,
                    "displayed_l2",
                )

    def consume(self, o, take, qty):
        self.available[int(o.side == 1)][take.price] -= qty


class Execution:
    def __init__(self, cfg):
        self.cfg = cfg
        self.books = {a: Book() for a in cfg.contracts}
        self.quotes = {}

    def observe(self, e, c):
        a = e["asset"]
        kind = e["kind"]
        if kind in ("snapshot", "depth"):
            self.books[a].update(e, c, self.cfg.max_book_age_ms)
        elif kind == "quote":
            bid, ask = positive(e["bid"]), positive(e["ask"])
            if bid >= ask or bid % c.tick or ask % c.tick:
                raise ValueError("invalid BBO")
            self.quotes[a] = ((e["ts"], e["seq"]), bid, ask)
        elif kind == "gap" or e.get("gap"):
            self.books[a].invalidate("source_gap")
            self.quotes.pop(a, None)

    def match(self, o, e, c):
        cfg = self.cfg
        if cfg.execution_mode == "book":
            book = self.books[o.asset]
            if not book.valid:
                return (), book.problem
            if e["ts"] - book.time > cfg.max_book_age_ms:
                return (), "stale_book"
            return book.offers(o), "ioc_unfilled"
        # A historical print is only a reference and participation ceiling.
        ref = positive(e["price"])
        spread = ref * cfg.half_spread_bps / BPS
        basis = "print_assumption"
        q = self.quotes.get(o.asset)
        if q and e["ts"] - q[0][0] <= cfg.max_book_age_ms:
            ref = (q[1] + q[2]) / 2
            spread = (q[2] - q[1]) / 2
            basis = "observed_bbo_approximation"
        slip = ref * cfg.slippage_bps / BPS
        impact = ref * cfg.impact_bps / BPS
        price = rounded(ref + o.side * (spread + slip + impact), c.tick, o.side)
        cap = rounded(
            positive(e["quantity"]) * cfg.trade_participation / c.multiplier, c.lot
        )
        qty = min(o.remaining, cap)
        if not qty or price <= 0:
            return (), "print_capacity_or_tick"
        # Adverse tick rounding is included in slippage.
        return (
            Take(
                qty,
                price,
                ref,
                spread,
                o.side * (price - ref) - spread - impact,
                impact,
                basis,
            ),
        ), "ioc_unfilled"

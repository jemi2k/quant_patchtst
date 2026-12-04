"""Linear, one-way contracts in one collateral currency; average-cost accounting."""

from dataclasses import dataclass
from decimal import Decimal

from .config import ZERO


@dataclass
class Position:
    qty: Decimal = ZERO
    average: Decimal = ZERO
    realized: Decimal = ZERO
    fees: Decimal = ZERO
    funding: Decimal = ZERO
    turnover: Decimal = ZERO
    spread: Decimal = ZERO
    slippage: Decimal = ZERO
    impact: Decimal = ZERO
    cycle_entry: Decimal = ZERO
    cycle_net: Decimal = ZERO
    cycle_start: int | None = None
    closed: int = 0
    wins: int = 0
    returns: Decimal = ZERO
    fills: int = 0

    def unrealized(self, p, m):
        return self.qty * m * (p - self.average)


class Portfolio:
    def __init__(self, cfg):
        self.cfg = cfg
        self.cash = cfg.initial_balance
        self.positions = {a: Position() for a in cfg.contracts}
        self.marks = {}
        self.margin = cfg.valuation == "mark"

    def reference(self, a, t):
        ref = self.marks.get(a)
        if ref is None or t - ref[0] > self.cfg.max_reference_age_ms:
            raise ValueError(f"{a}: missing or stale {self.cfg.valuation} at {t}")
        return ref[1]

    def state(self, t):
        equity = self.cash
        gross = net = initial = maintenance = ZERO
        for a, p in self.positions.items():
            if not p.qty:
                continue
            c = self.cfg.contracts[a]
            mark = self.reference(a, t)
            n = p.qty * c.multiplier * mark
            equity += p.unrealized(mark, c.multiplier)
            gross += abs(n)
            net += n
            initial += abs(n) / c.leverage
            maintenance += abs(n) * c.maintenance_rate
        return dict(
            equity=equity,
            balance=self.cash,
            gross_exposure=gross,
            net_exposure=net,
            available=equity - initial,
            initial_margin=initial if self.margin else None,
            maintenance_margin=maintenance if self.margin else None,
            leverage=gross / equity if equity > 0 else None,
            margin_utilization=initial / equity if self.margin and equity > 0 else None,
            maintenance_breach=bool(gross and equity <= maintenance)
            if self.margin
            else None,
        )

    def funding(self, a, t, rate):
        p = self.positions[a]
        c = self.cfg.contracts[a]
        amount = -p.qty * c.multiplier * self.reference(a, t) * rate
        self.cash += amount
        p.funding += amount
        p.cycle_net += amount
        return amount

    def apply(self, o, t, take, qty):
        a = o.asset
        p = self.positions[a]
        c = self.cfg.contracts[a]
        signed = o.side * qty
        old = p.qty
        new = old + signed
        price = take.price
        m = c.multiplier
        closing = min(abs(old), qty) if old * signed < 0 else ZERO
        opening = qty - closing
        pnl = (price - p.average) * m * closing * (1 if old > 0 else -1)
        closed_fee = c.fee(closing * price * m, "taker")
        open_fee = c.fee(opening * price * m, "taker")
        fee = closed_fee + open_fee
        p.realized += pnl
        p.fees += fee
        p.turnover += qty * price * m
        p.fills += 1
        p.spread += take.spread * qty * m
        p.slippage += take.slippage * qty * m
        p.impact += take.impact * qty * m
        self.cash += pnl - fee
        p.cycle_net += pnl - closed_fee
        trip = None
        if closing and closing == abs(old):
            r = p.cycle_net / p.cycle_entry
            trip = dict(
                asset=a,
                start_ms=p.cycle_start,
                end_ms=t,
                entry_notional=p.cycle_entry,
                net_pnl=p.cycle_net,
                net_return=r,
                side="long" if old > 0 else "short",
            )
            p.closed += 1
            p.wins += int(p.cycle_net > 0)
            p.returns += r
            p.cycle_entry = p.cycle_net = ZERO
            p.cycle_start = None
            p.average = ZERO
        if opening:
            if p.cycle_start is None:
                p.cycle_start = t
            carry = abs(old) - closing
            p.average = (carry * p.average + opening * price) / (carry + opening)
            p.cycle_entry += opening * price * m
            p.cycle_net -= open_fee
        p.qty = new
        return dict(
            realized=pnl, fee=fee, position=new, average_entry=p.average, cash=self.cash
        ), trip


class Risk:
    def __init__(self, portfolio):
        self.p = portfolio

    def permitted(self, o, t, take):
        p = self.p
        a = o.asset
        c = p.cfg.contracts[a]
        old = p.positions[a].qty
        # Valuation on all exposed instruments must be fresh before matching.
        state = p.state(t)
        try:
            mark = p.reference(a, t)
        except ValueError:
            return ZERO, "no_fresh_reference"
        delta = o.side * take.qty
        new = old + delta
        reduction = min(take.qty, abs(old)) if old * delta < 0 else ZERO
        if reduction == take.qty:
            return take.qty, None
        change = (abs(new) - abs(old)) * c.multiplier * mark
        fee = c.fee(take.qty * c.multiplier * take.price, "taker")
        execution_pnl = delta * c.multiplier * (mark - take.price)
        if abs(new) > c.max_position:
            return reduction, "position_limit"
        if state["gross_exposure"] + change > p.cfg.max_gross_notional:
            return reduction, "gross_notional_limit"
        if (
            state["maintenance_breach"]
            or state["available"] + execution_pnl - fee - change / c.leverage < 0
        ):
            return reduction, "insufficient_collateral"
        return take.qty, None

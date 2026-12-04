"""Explicit contract, execution and strategy parameters for linear perpetuals."""

from dataclasses import dataclass, fields
from decimal import Decimal, ROUND_DOWN, ROUND_CEILING, ROUND_FLOOR
from types import MappingProxyType

ZERO = Decimal(0)
ONE = Decimal(1)
BPS = Decimal(10000)


def number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("expected a finite decimal number")
    n = Decimal(str(value))
    if not n.is_finite():
        raise ValueError("nonfinite number")
    return n


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("expected integer >= %d" % minimum)
    return value


def decimals(obj, names):
    for key in names.split():
        object.__setattr__(obj, key, number(getattr(obj, key)))


def rounded(value, step, direction=0):
    rule = {0: ROUND_DOWN, 1: ROUND_CEILING, -1: ROUND_FLOOR}[direction]
    return (value / step).to_integral_value(rounding=rule) * step


@dataclass(frozen=True)
class Contract:
    quote_currency: str
    multiplier: Decimal  # base units per contract
    tick: Decimal
    lot: Decimal
    quantity_precision: int
    min_qty: Decimal
    min_notional: Decimal
    maker_fee: Decimal
    taker_fee: Decimal
    leverage: Decimal
    maintenance_rate: Decimal
    max_position: Decimal
    funding_interval_ms: int
    funding_anchor_ms: int

    def __post_init__(self):
        decimals(
            self,
            "multiplier tick lot min_qty min_notional maker_fee taker_fee leverage maintenance_rate max_position",
        )
        integer(self.quantity_precision)
        integer(self.funding_interval_ms, 1)
        integer(self.funding_anchor_ms)
        if (
            self.quote_currency not in ("USD", "USDT")
            or min(self.multiplier, self.tick, self.lot, self.max_position) <= 0
        ):
            raise ValueError("invalid linear contract")
        if (
            self.quantity_precision > 18
            or self.lot.normalize().as_tuple().exponent < -self.quantity_precision
        ):
            raise ValueError("lot exceeds quantity precision")
        if (
            self.min_qty < 0
            or self.min_notional < 0
            or not -1 < self.maker_fee < 1
            or not 0 <= self.taker_fee < 1
        ):
            raise ValueError("invalid minima or fee rate")
        if self.leverage < 1 or not 0 <= self.maintenance_rate < ONE / self.leverage:
            raise ValueError("invalid margin settings")

    def fee(self, notional, liquidity):
        return notional * {"taker": self.taker_fee, "maker": self.maker_fee}[liquidity]


@dataclass(frozen=True)
class Threshold:
    long_threshold: Decimal
    short_threshold: Decimal
    size: Decimal  # contracts per target position
    conflict: str  # flat, hold, long, short
    neutral: str  # flat or hold
    reverse: bool
    order_type: str = "market"  # market or limit_ioc
    limit_offset_bps: Decimal = ZERO
    max_holding_bars: int | None = None

    def __post_init__(self):
        if self.max_holding_bars is not None:
            integer(self.max_holding_bars, 1)
        decimals(self, "long_threshold short_threshold size limit_offset_bps")
        if (
            min(self.long_threshold, self.short_threshold) < 0
            or max(self.long_threshold, self.short_threshold) > 1
            or self.size <= 0
        ):
            raise ValueError("invalid threshold or target size")
        if (
            self.conflict not in ("flat", "hold", "long", "short")
            or self.neutral not in ("flat", "hold")
            or type(self.reverse) is not bool
        ):
            raise ValueError("invalid strategy policy")
        if (
            self.order_type not in ("market", "limit_ioc")
            or not 0 <= self.limit_offset_bps < BPS
        ):
            raise ValueError("invalid IOC policy")

    def target(self, scores, current, held_bars=0):
        if (
            self.max_holding_bars is not None
            and current
            and held_bars >= self.max_holding_bars
        ):
            return ZERO
        long = "long" in scores and number(scores["long"]) >= self.long_threshold
        short = "short" in scores and number(scores["short"]) >= self.short_threshold
        action = self.neutral
        if long and short:
            action = self.conflict
        elif long:
            action = "long"
        elif short:
            action = "short"
        target = {
            "long": self.size,
            "short": -self.size,
            "hold": current,
            "flat": ZERO,
        }[action]
        return ZERO if not self.reverse and target * current < 0 else target


@dataclass(frozen=True)
class BacktestConfig:
    start_ms: int  # inclusive; earlier events may warm inputs
    end_ms: int  # exclusive
    contracts: dict
    strategy: Threshold
    initial_balance: Decimal
    max_gross_notional: Decimal
    execution_mode: str  # book or trade_only
    valuation: str  # mark or unlevered_trade_reference
    funding: str  # historical or assume_zero
    decision_latency_ms: int
    network_latency_ms: int
    order_ttl_ms: int  # from arrival
    max_book_age_ms: int
    max_reference_age_ms: int
    half_spread_bps: Decimal
    slippage_bps: Decimal
    impact_bps: Decimal
    trade_participation: Decimal
    data_origin: str = "user_supplied"

    def __post_init__(self):
        if self.data_origin not in ("synthetic", "historical", "user_supplied"):
            raise ValueError("unknown market-data origin")
        roster = {
            k: (Contract(**v) if isinstance(v, dict) else v)
            for k, v in self.contracts.items()
        }
        if not roster or any(
            not isinstance(s, str) or not s or not isinstance(v, Contract)
            for s, v in roster.items()
        ):
            raise ValueError("supply instrument specifications")
        if len({v.quote_currency for v in roster.values()}) != 1:
            raise ValueError("one collateral and quote currency per portfolio")
        object.__setattr__(self, "contracts", MappingProxyType(roster))
        if isinstance(self.strategy, dict):
            object.__setattr__(self, "strategy", Threshold(**self.strategy))
        if not isinstance(self.strategy, Threshold):
            raise ValueError("expected threshold strategy")
        for k in (
            "start_ms",
            "end_ms",
            "decision_latency_ms",
            "network_latency_ms",
            "max_book_age_ms",
            "max_reference_age_ms",
            "order_ttl_ms",
        ):
            integer(getattr(self, k))
        decimals(
            self,
            "initial_balance max_gross_notional half_spread_bps slippage_bps impact_bps trade_participation",
        )
        if (
            self.start_ms >= self.end_ms
            or min(self.initial_balance, self.max_gross_notional, self.order_ttl_ms)
            <= 0
        ):
            raise ValueError("invalid interval, capital or TTL")
        if self.execution_mode not in ("book", "trade_only") or self.funding not in (
            "historical",
            "assume_zero",
        ):
            raise ValueError("declare execution and funding policy")
        if self.valuation not in ("mark", "unlevered_trade_reference"):
            raise ValueError("declare valuation policy")
        if self.valuation == "unlevered_trade_reference" and (
            self.funding != "assume_zero"
            or any(c.leverage != 1 for c in roster.values())
        ):
            raise ValueError(
                "trade-reference scenario requires leverage 1 and explicit zero funding"
            )
        costs = (self.half_spread_bps, self.slippage_bps, self.impact_bps)
        if min(costs) < 0 or sum(costs) >= BPS or not 0 < self.trade_participation <= 1:
            raise ValueError("invalid execution costs or print participation")
        if self.execution_mode == "book" and (
            any(costs) or self.trade_participation != 1
        ):
            raise ValueError("book mode uses observed prices and available depth")
        if self.execution_mode == "trade_only" and self.strategy.order_type != "market":
            raise ValueError("limit execution requires L2")


def plain(obj):
    if isinstance(obj, Decimal):
        return str(obj)
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, (dict, MappingProxyType)):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj
